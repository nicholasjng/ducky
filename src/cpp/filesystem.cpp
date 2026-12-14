#include "filesystem.hpp"

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <atomic>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "connection.hpp"
#include "ducky.hpp"
#include "gil.hpp"
#include "v2.hpp"

namespace ducky {

// Python file systems: DuckDB's file operations on the paths of a few prefixes call an
// adapter (ducky._filesystem.FsspecAdapter) around an fsspec filesystem.
// DuckDB calls from its own threads, several at once, so each callback takes the GIL only
// around its Python call. Reads are positional, so they keep no per-file Python state.

namespace {

using V2Vfs = V2Handle<duckdb_v2_vfs_handle, &duckdb_v2_vfs_destroy>;
using V2FileMetadata = V2Handle<duckdb_v2_file_metadata_handle, &duckdb_v2_file_metadata_destroy>;
using V2FileListing = V2Handle<duckdb_v2_file_listing_handle, &duckdb_v2_file_listing_destroy>;

// The file system's user data. Destroying it needs the GIL.
struct FileSystemContext {
    Kept adapter;  // owned by the database's state, until the database closes
    std::string name;
};

// One open file. Destroying a written one needs the GIL.
struct OpenFile {
    std::string path;
    // Set for a file opened for writing: the fsspec file, which publishes it on close.
    nb::object writer;
    std::atomic<idx_t> written{0};  // the size of a written file
    V2FileMetadata metadata;        // what a read file's open learned
};

// An error with the code DuckDB should see, such as a missing file.
struct IoError : DuckyError {
    IoError(DUCKDB_V2_ERROR code, const std::string& what) : DuckyError(what), code(code) {}
    DUCKDB_V2_ERROR code;
};

void set_error(duckdb_v2_error_info_handle* err, DUCKDB_V2_ERROR code, const char* text) {
    duckdb_v2_error_info_set_code(*err, code);
    duckdb_v2_error_info_set_text(*err, text, std::strlen(text));
}

// "Type: message" of a Python exception, without the traceback.
std::string describe(nb::python_error& e) {
    try {
        return nb::cast<std::string>(e.type().attr("__name__")) + ": " +
               nb::cast<std::string>(nb::str(e.value()));
    } catch (...) {
        return e.what();
    }
}

// Exceptions must not cross into DuckDB. Python's FileNotFoundError and FileExistsError reach
// it as the codes it tells apart, so a missing path reads as one.
// A Python error needs the GIL to inspect, which callers hold where one can arise.
template <typename Body>
void report_io(duckdb_v2_error_info_handle* err, const char* op, std::string_view path,
               Body&& body) {
    auto failed = [&](const std::string& why) {
        return "ducky: " + std::string(op) + " of '" + std::string(path) + "' failed: " + why;
    };
    try {
        std::forward<Body>(body)();
    } catch (nb::python_error& e) {
        DUCKDB_V2_ERROR code = DUCKDB_V2_ERROR_IO_GENERAL;
        if (e.matches(PyExc_FileNotFoundError)) {
            code = DUCKDB_V2_ERROR_IO_FILE_NOT_FOUND;
        } else if (e.matches(PyExc_FileExistsError)) {
            code = DUCKDB_V2_ERROR_IO_FILE_EXISTS;
        }
        set_error(err, code, failed(describe(e)).c_str());
    } catch (const IoError& e) {
        set_error(err, e.code, e.what());
    } catch (const nb::cast_error&) {
        set_error(err, DUCKDB_V2_ERROR_IO_GENERAL,
                  failed("the filesystem adapter returned a value of the wrong type").c_str());
    } catch (const std::exception& e) {
        set_error(err, DUCKDB_V2_ERROR_IO_GENERAL, failed(e.what()).c_str());
    }
}

const FileSystemContext& context_of(duckdb_v2_vfs_info_handle info) {
    V2Error e;
    void* data = nullptr;
    e.check(duckdb_v2_vfs_info_get_user_data(info, &data, e.out()));
    return *static_cast<const FileSystemContext*>(data);
}

nb::object adapter_of(duckdb_v2_vfs_info_handle info) {
    return nb::borrow(context_of(info).adapter.get());
}

// What the adapter reports about a path: (type, size, mtime_us, version), None where unknown.
struct Entry {
    DUCKDB_V2_FILE_TYPE type = DUCKDB_V2_FILE_TYPE_REGULAR;
    std::optional<idx_t> size;
    std::optional<int64_t> last_modified;
    std::optional<std::string> version;
};

// The fields from `first` on are size, mtime and version.
Entry entry_from(nb::handle fields, size_t first, DUCKDB_V2_FILE_TYPE type) {
    Entry e;
    e.type = type;
    nb::handle size = fields[first];
    nb::handle mtime = fields[first + 1];
    nb::handle version = fields[first + 2];
    if (!size.is_none()) e.size = nb::cast<idx_t>(size);
    if (!mtime.is_none()) e.last_modified = nb::cast<int64_t>(mtime);
    if (!version.is_none()) e.version = nb::cast<std::string>(version);
    return e;
}

DUCKDB_V2_FILE_TYPE type_from(nb::handle type) {
    switch (nb::cast<int>(type)) {
        case DUCKDB_V2_FILE_TYPE_REGULAR:
            return DUCKDB_V2_FILE_TYPE_REGULAR;
        case DUCKDB_V2_FILE_TYPE_DIRECTORY:
            return DUCKDB_V2_FILE_TYPE_DIRECTORY;
        default:
            return DUCKDB_V2_FILE_TYPE_OTHER;
    }
}

V2FileMetadata metadata_of(const Entry& entry) {
    V2Error e;
    V2FileMetadata m;
    e.check(duckdb_v2_file_metadata_create(m.out(), e.out()));
    e.check(duckdb_v2_file_metadata_set_type(m.get(), entry.type, e.out()));
    if (entry.size) e.check(duckdb_v2_file_metadata_set_size(m.get(), *entry.size, e.out()));
    if (entry.last_modified) {
        e.check(duckdb_v2_file_metadata_set_last_modified(m.get(), *entry.last_modified, e.out()));
    }
    if (entry.version) {
        e.check(duckdb_v2_file_metadata_set_version_tag(m.get(), entry.version->data(),
                                                        entry.version->size(), e.out()));
    }
    return m;
}

V2FileMetadata copy_metadata(duckdb_v2_file_metadata_view_handle view) {
    V2Error e;
    V2FileMetadata m;
    e.check(duckdb_v2_file_metadata_create(m.out(), e.out()));
    e.check(duckdb_v2_file_metadata_copy(m.get(), view, e.out()));
    return m;
}

duckdb_v2_file_metadata_view_handle view_of(const V2FileMetadata& m) {
    V2Error e;
    duckdb_v2_file_metadata_view_handle view = nullptr;
    e.check(duckdb_v2_file_metadata_as_view(m.get(), &view, e.out()));
    return view;
}

// The size a listing told DuckDB, which then needs no lookup.
std::optional<idx_t> known_size(duckdb_v2_file_metadata_view_handle view) {
    if (!view) return std::nullopt;
    V2Error e;
    idx_t size = 0;
    bool known = false;
    e.check(duckdb_v2_file_metadata_view_get_size(view, &size, &known, e.out()));
    if (!known) return std::nullopt;
    return size;
}

nb::str py_path(const char* path, idx_t length) { return nb::str(path, length); }

// --- File system callbacks ---

void fs_stat(duckdb_v2_vfs_info_handle info, duckdb_v2_vfs_stat_info_handle, const char* path,
             idx_t path_length, duckdb_v2_file_metadata_handle* metadata, bool* exists,
             duckdb_v2_error_info_handle* err) {
    nb::gil_scoped_acquire gil;
    report_io(err, "stat", std::string_view(path, path_length), [&] {
        nb::object entry = adapter_of(info).attr("info")(py_path(path, path_length));
        if (entry.is_none()) return;
        *metadata = metadata_of(entry_from(entry, 1, type_from(entry[0]))).release();
        *exists = true;
    });
}

void fs_list(duckdb_v2_vfs_info_handle info, duckdb_v2_vfs_list_info_handle, const char* path,
             idx_t path_length, duckdb_v2_file_listing_handle* listing,
             duckdb_v2_error_info_handle* err) {
    nb::gil_scoped_acquire gil;
    report_io(err, "list", std::string_view(path, path_length), [&] {
        nb::object entries = adapter_of(info).attr("ls")(py_path(path, path_length));
        V2Error e;
        V2FileListing out;
        e.check(duckdb_v2_file_listing_create(out.out(), e.out()));
        for (nb::handle item : entries) {
            std::string name = nb::cast<std::string>(item[0]);
            Entry entry = entry_from(item, 2, type_from(item[1]));
            V2FileMetadata m = metadata_of(entry);
            e.check(duckdb_v2_file_listing_add_entry(out.get(), name.data(), name.size(),
                                                     entry.type, view_of(m), e.out()));
        }
        *listing = out.release();
    });
}

void fs_glob(duckdb_v2_vfs_info_handle info, duckdb_v2_vfs_glob_info_handle, const char* pattern,
             idx_t pattern_length, duckdb_v2_file_listing_handle* listing,
             duckdb_v2_error_info_handle* err) {
    nb::gil_scoped_acquire gil;
    report_io(err, "glob", std::string_view(pattern, pattern_length), [&] {
        nb::object matches = adapter_of(info).attr("glob")(py_path(pattern, pattern_length));
        V2Error e;
        V2FileListing out;
        e.check(duckdb_v2_file_listing_create(out.out(), e.out()));
        for (nb::handle item : matches) {
            std::string path = nb::cast<std::string>(item[0]);
            // The open of a match gets this back, and needs no lookup of its own.
            V2FileMetadata m = metadata_of(entry_from(item, 1, DUCKDB_V2_FILE_TYPE_REGULAR));
            e.check(duckdb_v2_file_listing_add_entry(out.get(), path.data(), path.size(),
                                                     DUCKDB_V2_FILE_TYPE_REGULAR, view_of(m),
                                                     e.out()));
        }
        *listing = out.release();
    });
}

void fs_remove_file(duckdb_v2_vfs_info_handle info, duckdb_v2_vfs_remove_file_info_handle,
                    const char* path, idx_t path_length, duckdb_v2_error_info_handle* err) {
    nb::gil_scoped_acquire gil;
    report_io(err, "remove", std::string_view(path, path_length), [&] { adapter_of(info).attr("rm_file")(py_path(path, path_length)); });
}

void fs_create_directory(duckdb_v2_vfs_info_handle info, duckdb_v2_vfs_create_directory_info_handle,
                         const char* path, idx_t path_length, duckdb_v2_error_info_handle* err) {
    nb::gil_scoped_acquire gil;
    report_io(err, "create directory", std::string_view(path, path_length), [&] { adapter_of(info).attr("makedirs")(py_path(path, path_length)); });
}

void fs_remove_directory(duckdb_v2_vfs_info_handle info, duckdb_v2_vfs_remove_directory_info_handle,
                         const char* path, idx_t path_length, duckdb_v2_error_info_handle* err) {
    nb::gil_scoped_acquire gil;
    report_io(err, "remove directory", std::string_view(path, path_length), [&] { adapter_of(info).attr("rm_dir")(py_path(path, path_length)); });
}

void fs_move(duckdb_v2_vfs_info_handle info, duckdb_v2_vfs_move_info_handle, const char* source,
             idx_t source_length, const char* target, idx_t target_length,
             duckdb_v2_error_info_handle* err) {
    nb::gil_scoped_acquire gil;
    report_io(err, "move", std::string_view(source, source_length), [&] {
        adapter_of(info).attr("mv")(py_path(source, source_length), py_path(target, target_length));
    });
}

// --- File callbacks ---

struct OpenFlags {
    bool read = false;
    bool write = false;
    bool append = false;
    bool exclusive = false;
};

OpenFlags parse_flags(const DUCKDB_V2_FILE_FLAG* flags, idx_t count) {
    OpenFlags out;
    for (idx_t i = 0; i < count; ++i) {
        switch (flags[i]) {
            case DUCKDB_V2_FILE_FLAG_READ:
                out.read = true;
                break;
            case DUCKDB_V2_FILE_FLAG_WRITE:
            case DUCKDB_V2_FILE_FLAG_CREATE:
            case DUCKDB_V2_FILE_FLAG_CREATE_NEW:
                out.write = true;
                break;
            case DUCKDB_V2_FILE_FLAG_APPEND:
                out.write = true;
                out.append = true;
                break;
            case DUCKDB_V2_FILE_FLAG_EXCLUSIVE_CREATE:
            case DUCKDB_V2_FILE_FLAG_PRIVATE:
                out.exclusive = true;
                break;
            default:  // locks, caching and logging hints
                break;
        }
    }
    return out;
}

void open_for_write(duckdb_v2_vfs_info_handle info, duckdb_v2_vfs_file_open_info_handle op,
                    nb::str path, OpenFile& file, const OpenFlags& flags,
                    duckdb_v2_file_metadata_handle* out_metadata) {
    const FileSystemContext& ctx = context_of(info);
    nb::object adapter = nb::borrow(ctx.adapter.get());
    if (flags.read) {
        throw DuckyError("file system '" + ctx.name +
                         "' cannot open a file for reading and writing");
    }
    if (flags.exclusive || flags.append) {
        nb::object existing = adapter.attr("info")(path);
        if (!existing.is_none()) {
            if (flags.exclusive) {
                throw IoError(DUCKDB_V2_ERROR_IO_FILE_EXISTS, "File exists: " + file.path);
            }
            if (!existing[1].is_none()) file.written = nb::cast<idx_t>(existing[1]);
        }
    }
    file.writer = adapter.attr("open_write")(path, flags.append);
    // fsspec files write forward only, as object stores upload, so DuckDB never seeks them.
    V2Error e;
    e.check(duckdb_v2_vfs_file_open_set_property(op, DUCKDB_V2_FILE_PROPERTY_IS_SEEKABLE, false,
                                                 e.out()));
    Entry entry;
    entry.size = file.written.load();
    *out_metadata = metadata_of(entry).release();
}

void open_for_read(duckdb_v2_vfs_info_handle info, nb::str path, OpenFile& file,
                   duckdb_v2_file_metadata_view_handle given,
                   duckdb_v2_file_metadata_handle* out_metadata) {
    if (known_size(given)) {
        // From a listing, which DuckDB keeps reporting for the file.
        file.metadata = copy_metadata(given);
        return;
    }
    nb::object entry = adapter_of(info).attr("info")(path);
    if (entry.is_none()) {
        throw IoError(DUCKDB_V2_ERROR_IO_FILE_NOT_FOUND, "No such file: " + file.path);
    }
    DUCKDB_V2_FILE_TYPE type = type_from(entry[0]);
    if (type == DUCKDB_V2_FILE_TYPE_DIRECTORY) {
        throw DuckyError("it is a directory");
    }
    file.metadata = metadata_of(entry_from(entry, 1, type));
    *out_metadata = copy_metadata(view_of(file.metadata)).release();
}

void file_open(duckdb_v2_vfs_info_handle info, duckdb_v2_vfs_file_open_info_handle op,
               const char* path, idx_t path_length, const DUCKDB_V2_FILE_FLAG* flags,
               idx_t flag_count, duckdb_v2_file_metadata_view_handle metadata,
               duckdb_v2_file_metadata_handle* out_metadata, duckdb_v2_error_info_handle* err) {
    nb::gil_scoped_acquire gil;
    report_io(err, "open", std::string_view(path, path_length), [&] {
        OpenFlags parsed = parse_flags(flags, flag_count);
        auto file = std::make_unique<OpenFile>();
        file->path.assign(path, path_length);
        nb::str name = py_path(path, path_length);
        if (parsed.write) {
            open_for_write(info, op, name, *file, parsed, out_metadata);
        } else {
            open_for_read(info, name, *file, metadata, out_metadata);
        }
        // A read file holds no Python object, so any thread may free it without the GIL.
        duckdb_v2_opaque_destroy_fn destroy =
            parsed.write ? &gil_delete<OpenFile> : &plain_delete<OpenFile>;
        V2Error e;
        v2_set_owned(&duckdb_v2_vfs_file_open_set_data, op, std::move(file), destroy, e);
    });
}

void file_close(duckdb_v2_vfs_info_handle, duckdb_v2_vfs_file_close_info_handle, void* data,
                duckdb_v2_error_info_handle* err) {
    auto& file = *static_cast<OpenFile*>(data);
    if (!file.writer.is_valid()) return;
    nb::gil_scoped_acquire gil;
    report_io(err, "close", file.path, [&] {
        // Published here: an object store completes its upload.
        nb::object writer = std::move(file.writer);
        writer.attr("close")();
    });
}

void file_abort(duckdb_v2_vfs_info_handle info, duckdb_v2_vfs_file_abort_info_handle, void* data,
                duckdb_v2_error_info_handle* err) {
    auto& file = *static_cast<OpenFile*>(data);
    if (!file.writer.is_valid()) return;
    nb::gil_scoped_acquire gil;
    report_io(err, "abort", file.path, [&] {
        nb::object writer = std::move(file.writer);
        adapter_of(info).attr("abort")(writer);
    });
}

void file_read_at(duckdb_v2_vfs_info_handle info, duckdb_v2_vfs_file_read_at_info_handle,
                  void* data, void* buffer, idx_t buffer_size, idx_t location, idx_t* bytes_read,
                  duckdb_v2_error_info_handle* err) {
    auto& file = *static_cast<OpenFile*>(data);
    nb::gil_scoped_acquire gil;
    report_io(err, "read", file.path, [&] {
        nb::object bytes = adapter_of(info).attr("read")(
            nb::str(file.path.data(), file.path.size()), location, location + buffer_size);
        Py_buffer view;
        if (PyObject_GetBuffer(bytes.ptr(), &view, PyBUF_SIMPLE) != 0) throw nb::python_error();
        auto len = static_cast<idx_t>(view.len);
        if (len > buffer_size) {
            PyBuffer_Release(&view);
            throw DuckyError("asked for " + std::to_string(buffer_size) + " bytes, got " +
                             std::to_string(len));
        }
        {
            nb::gil_scoped_release release;
            std::memcpy(buffer, view.buf, len);
        }
        PyBuffer_Release(&view);
        *bytes_read = len;
    });
}

void file_write_at(duckdb_v2_vfs_info_handle, duckdb_v2_vfs_file_write_at_info_handle, void* data,
                   const void* buffer, idx_t buffer_size, idx_t, idx_t* bytes_written,
                   duckdb_v2_error_info_handle* err) {
    // The file is not seekable, so every write continues where the last one ended.
    auto& file = *static_cast<OpenFile*>(data);
    nb::gil_scoped_acquire gil;
    report_io(err, "write", file.path, [&] {
        if (!file.writer.is_valid())
            throw DuckyError("the file is closed");
        nb::object view =
            nb::steal(PyMemoryView_FromMemory(static_cast<char*>(const_cast<void*>(buffer)),
                                              static_cast<Py_ssize_t>(buffer_size), PyBUF_READ));
        if (!view.is_valid()) throw nb::python_error();
        nb::object n = file.writer.attr("write")(view);
        // DuckDB reuses the buffer, so a file that kept the view would read other bytes.
        view.attr("release")();
        idx_t written = n.is_none() ? buffer_size : nb::cast<idx_t>(n);
        if (written > buffer_size) {
            throw DuckyError("wrote " + std::to_string(buffer_size) + " bytes, reported " +
                             std::to_string(written));
        }
        file.written += written;
        *bytes_written = written;
    });
}

void file_stat(duckdb_v2_vfs_info_handle, duckdb_v2_vfs_file_stat_info_handle, void* data,
               duckdb_v2_file_metadata_handle* metadata, duckdb_v2_error_info_handle* err) {
    auto& file = *static_cast<OpenFile*>(data);
    report_io(err, "stat", file.path, [&] {
        if (file.metadata) {
            *metadata = copy_metadata(view_of(file.metadata)).release();
            return;
        }
        Entry entry;
        entry.size = file.written.load();
        *metadata = metadata_of(entry).release();
    });
}

}  // namespace

void register_filesystem(Connection& con, nb::object filesystem, nb::object protocols) {
    std::shared_ptr<DuckDBHandle> handle = con.open_handle();
    nb::object spec =
        nb::module_::import_("ducky._filesystem").attr("adapt")(filesystem, protocols);
    auto name = nb::cast<std::string>(spec[0]);
    auto prefixes = nb::cast<std::vector<std::string>>(spec[1]);
    nb::object adapter = spec[2];

    const std::string failed = "ducky: failed to register filesystem '" + name + "': ";
    V2Error err;
    auto check = [&](DUCKDB_V2_ERROR code) { err.check(code, failed); };
    V2Vfs vfs;
    check(duckdb_v2_vfs_create_with_connection(handle->connection_v2, vfs.out(), err.out()));
    check(duckdb_v2_vfs_set_name(vfs.get(), name.data(), name.size(), err.out()));
    for (const std::string& prefix : prefixes) {
        check(duckdb_v2_vfs_add_prefix(vfs.get(), prefix.data(), prefix.size(), err.out()));
    }
    check(duckdb_v2_vfs_set_stat_callback(vfs.get(), &fs_stat, err.out()));
    check(duckdb_v2_vfs_set_list_callback(vfs.get(), &fs_list, err.out()));
    check(duckdb_v2_vfs_set_glob_callback(vfs.get(), &fs_glob, err.out()));
    check(duckdb_v2_vfs_set_remove_file_callback(vfs.get(), &fs_remove_file, err.out()));
    check(duckdb_v2_vfs_set_create_directory_callback(vfs.get(), &fs_create_directory, err.out()));
    check(duckdb_v2_vfs_set_remove_directory_callback(vfs.get(), &fs_remove_directory, err.out()));
    check(duckdb_v2_vfs_set_move_callback(vfs.get(), &fs_move, err.out()));
    check(duckdb_v2_vfs_set_file_open_callback(vfs.get(), &file_open, err.out()));
    check(duckdb_v2_vfs_set_file_close_callback(vfs.get(), &file_close, err.out()));
    check(duckdb_v2_vfs_set_file_abort_callback(vfs.get(), &file_abort, err.out()));
    check(duckdb_v2_vfs_set_file_read_at_callback(vfs.get(), &file_read_at, err.out()));
    check(duckdb_v2_vfs_set_file_write_at_callback(vfs.get(), &file_write_at, err.out()));
    check(duckdb_v2_vfs_set_file_stat_callback(vfs.get(), &file_stat, err.out()));

    auto ctx = std::make_unique<FileSystemContext>();
    ctx->name = name;
    // Kept only now, so a configuration that failed above leaves nothing behind.
    // The database frees the context when it closes, or the handle does if registration fails.
    ctx->adapter = handle->keep(std::move(adapter));
    v2_set_owned(&duckdb_v2_vfs_set_user_data, vfs.get(), std::move(ctx), err, failed);

    DUCKDB_V2_ERROR code;
    {
        // Another thread's query may hold the database's locks while it waits for the GIL.
        ScopedGilRelease release;
        code = duckdb_v2_vfs_register(vfs.get(), err.out());
    }
    check(code);
}

}  // namespace ducky
