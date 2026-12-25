#pragma once

#ifdef _WIN32
#   define WIN32_LEAN_AND_MEAN
#   ifndef NOMINMAX
#       define NOMINMAX
#   endif
#   include <windows.h>
#   include <winevt.h>
#else
#    include <dlfcn.h>
#    include <unistd.h>
#endif
#if __has_include(<filesystem>)
#include <filesystem>
namespace fs = std::filesystem;
#else
#include <dirent.h>
#include <memory>
#include <sys/stat.h>
#include <system_error>
#include <string>
#include <vector>
namespace ggml_compat_fs {
enum class directory_options { none = 0, skip_permission_denied = 1 };
class path {
    std::string s_;
public:
    path() = default;
    path(const std::string & s) : s_(s) {}
    path(const char * s) : s_(s ? s : "") {}
    const std::string & native() const { return s_; }
    const std::string & string() const { return s_; }
    std::string u8string() const { return s_; }
    const char * c_str() const { return s_.c_str(); }
    bool empty() const { return s_.empty(); }
    path filename() const {
        auto p = s_.find_last_of("/");
        return p == std::string::npos ? path(s_) : path(s_.substr(p + 1));
    }
    path extension() const {
        std::string fn = filename().string();
        auto p = fn.find_last_of(".");
        return (p == std::string::npos || p == 0) ? path("") : path(fn.substr(p));
    }
    path parent_path() const {
        auto p = s_.find_last_of("/");
        if (p == std::string::npos) return path("");
        return p == 0 ? path("/") : path(s_.substr(0, p));
    }
    path operator/(const path & o) const {
        if (s_.empty()) return o;
        if (o.s_.empty()) return *this;
        if (s_.back() == 47) return path(s_ + o.s_);
        return path(s_ + "/" + o.s_);
    }
    bool operator==(const path & o) const { return s_ == o.s_; }
    bool operator!=(const path & o) const { return s_ != o.s_; }
    operator std::string() const { return s_; }
};
inline path u8path(const std::string & s) { return path(s); }
inline path current_path() {
    char buf[4096];
    return getcwd(buf, sizeof(buf)) ? path(buf) : path(".");
}
inline bool exists(const path & p, std::error_code & ec) {
    ec.clear(); struct stat st; return stat(p.c_str(), &st) == 0;
}
inline bool exists(const path & p) { std::error_code ec; return exists(p, ec); }
inline bool is_regular_file(const path & p, std::error_code & ec) {
    ec.clear(); struct stat st; return stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}
class directory_entry {
    ggml_compat_fs::path p_;
public:
    explicit directory_entry(ggml_compat_fs::path p) : p_(std::move(p)) {}
    const ggml_compat_fs::path & path() const { return p_; }
    operator const ggml_compat_fs::path &() const { return p_; }
    bool is_regular_file(std::error_code & ec) const { return ggml_compat_fs::is_regular_file(p_, ec); }
};
class directory_iterator {
    std::vector<directory_entry> entries_;
public:
    directory_iterator() = default;
    directory_iterator(const ggml_compat_fs::path & dir, directory_options = directory_options::none) {
        DIR * d = opendir(dir.c_str());
        if (!d) return;
        while (auto * e = readdir(d)) {
            std::string n(e->d_name);
            if (n == "." || n == "..") continue;
            entries_.emplace_back(dir / ggml_compat_fs::path(n));
        }
        closedir(d);
    }
    std::vector<directory_entry>::const_iterator begin() const { return entries_.begin(); }
    std::vector<directory_entry>::const_iterator end() const { return entries_.end(); }
};
} // namespace ggml_compat_fs
namespace fs = ggml_compat_fs;
#endif


#ifdef _WIN32

using dl_handle = std::remove_pointer_t<HMODULE>;

struct dl_handle_deleter {
    void operator()(HMODULE handle) {
        FreeLibrary(handle);
    }
};

#else

using dl_handle = void;

struct dl_handle_deleter {
    void operator()(void * handle) {
        dlclose(handle);
    }
};

#endif

using dl_handle_ptr = std::unique_ptr<dl_handle, dl_handle_deleter>;

dl_handle * dl_load_library(const fs::path & path);
void * dl_get_sym(dl_handle * handle, const char * name);
const char * dl_error();

