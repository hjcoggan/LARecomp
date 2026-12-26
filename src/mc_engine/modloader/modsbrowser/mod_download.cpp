#include "mod_download.h"
#include "mod_path_rules.h"
#include "settings/immortal.h"

#include "mc_engine/modloader/modloader.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <thread>
#include <unordered_map>

#include <rex/platform/file.h>

#include "larecomp_log.h"
#include "../../online/protocol/browser_protocol.h"
#include "../../online/socket_safety.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
using SocketHandle = SOCKET;
constexpr SocketHandle kNoSocket = INVALID_SOCKET;
static void CloseSocket(SocketHandle s) { closesocket(s); }
#else
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
using SocketHandle = int;
constexpr SocketHandle kNoSocket = -1;
static void CloseSocket(SocketHandle s) { close(s); }
#endif

#include "../../online/server_alias_lookup.h"

#include "mod_download_publish_rules.h"

namespace fs = std::filesystem;

namespace larecomp::browser {
namespace {

constexpr uint64_t kMaxTotalBytes = 4ull << 30;
constexpr uint64_t kMaxFileBytes = 2ull << 30;
constexpr size_t kMaxManifestBytes = 8u << 20;
constexpr int kMaxMods = 64;
constexpr int kTimeoutMs = 15000;
constexpr uint64_t kMaxImageBytes = 1u << 20;
constexpr size_t kMaxInfoWorkers = 12;
constexpr size_t kMaxIdleConnsPerPool = 16;
constexpr size_t kMaxDnsCacheEntries = 128;
constexpr auto kDnsCacheTtl = std::chrono::seconds(60);

using download::Utf8;

// A path from UTF-8 text (fs::u8path is deprecated in C++20).
fs::path FromUtf8(const std::string& s) { return fs::path(std::u8string(s.begin(), s.end())); }

fs::path ModelsDir() { return mc::modloader::ModRootDir(rex::platform::GetExecutableFolder()); }

fs::path LocalPath(const fs::path& root, const std::string& rel) {
    fs::path out = root;
    size_t start = 0;
    while (start <= rel.size()) {
        size_t slash = rel.find('/', start);
        if (slash == std::string::npos) slash = rel.size();
        out /= FromUtf8(rel.substr(start, slash - start));
        start = slash + 1;
    }
    return out;
}

std::optional<uint64_t> ReadFileHash(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) return std::nullopt;
    Fnv1a64 hash;
    std::vector<char> buffer(1 << 20);
    while (file) {
        file.read(buffer.data(), std::streamsize(buffer.size()));
        hash.Add(buffer.data(), size_t(file.gcount()));
    }
    if (file.bad() || !file.eof()) return std::nullopt;
    return hash.h;
}

// Hash of a local file, remembered by (path, size, mtime): tokyo alone is
// ~275 MB, and the check runs on every join.
bool LocalHash(const fs::path& p, uint64_t size, uint64_t* out) {
    static std::mutex m;
    static std::map<std::string, std::pair<std::pair<uint64_t, int64_t>, uint64_t>>& cache = larecomp::Leak<std::map<std::string, std::pair<std::pair<uint64_t, int64_t>, uint64_t>>>();
    std::error_code ec;
    const auto mtime = fs::last_write_time(p, ec);
    if (ec) return false;
    const int64_t t = int64_t(mtime.time_since_epoch().count());
    const std::string key = Utf8(p);
    {
        std::lock_guard<std::mutex> lk(m);
        auto it = cache.find(key);
        if (it != cache.end() && it->second.first == std::make_pair(size, t)) {
            *out = it->second.second;
            return true;
        }
    }
    const auto hash = ReadFileHash(p);
    if (!hash) return false;
    std::lock_guard<std::mutex> lk(m);
    cache[key] = {{size, t}, *hash};
    *out = *hash;
    return true;
}

bool LocalFileMatches(const fs::path& p, const ModFile& f) {
    std::error_code ec;
    if (!fs::is_regular_file(p, ec) || fs::file_size(p, ec) != f.bytes || ec) return false;
    uint64_t h = 0;
    return LocalHash(p, f.bytes, &h) && h == f.hash;
}

void EnsureWinsock() {
#ifdef _WIN32
    static bool started = [] {
        WSADATA data;
        return WSAStartup(MAKEWORD(2, 2), &data) == 0;
    }();
    (void)started;
#endif
}

struct CachedAddr {
    sockaddr_in addr{};
    std::chrono::steady_clock::time_point expires{};
};

std::mutex& DnsCacheMutex() {
    static std::mutex m;
    return m;
}

std::unordered_map<std::string, CachedAddr>& DnsCache() {
    static auto& cache = larecomp::Leak<std::unordered_map<std::string, CachedAddr>>();
    return cache;
}

bool ResolveIpv4(const std::string& connect_host, uint16_t port, bool bypass_cache,
                 sockaddr_in* out, bool* from_cache) {
    *from_cache = false;
    const std::string key = connect_host + ":" + std::to_string(port);
    const auto now = std::chrono::steady_clock::now();
    if (!bypass_cache) {
        std::lock_guard<std::mutex> lk(DnsCacheMutex());
        auto it = DnsCache().find(key);
        if (it != DnsCache().end()) {
            if (now < it->second.expires) {
                *out = it->second.addr;
                *from_cache = true;
                return true;
            }
            DnsCache().erase(it);
        }
    }
    addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    if (getaddrinfo(connect_host.c_str(), std::to_string(port).c_str(), &hints, &res) != 0 || !res) {
        return false;
    }
    bool ok = false;
    if (res->ai_family == AF_INET && res->ai_addrlen >= sizeof(sockaddr_in)) {
        std::memcpy(out, res->ai_addr, sizeof(sockaddr_in));
        ok = true;
    }
    freeaddrinfo(res);
    if (ok) {
        std::lock_guard<std::mutex> lk(DnsCacheMutex());
        auto& cache = DnsCache();
        if (cache.size() >= kMaxDnsCacheEntries) {
            for (auto it = cache.begin(); it != cache.end();) {
                if (now >= it->second.expires) it = cache.erase(it);
                else ++it;
            }
            if (cache.size() >= kMaxDnsCacheEntries) cache.erase(cache.begin());
        }
        cache[key] = CachedAddr{*out, now + kDnsCacheTtl};
    }
    return ok;
}

void InvalidateDnsCache(const std::string& connect_host, uint16_t port) {
    const std::string key = connect_host + ":" + std::to_string(port);
    std::lock_guard<std::mutex> lk(DnsCacheMutex());
    DnsCache().erase(key);
}

void ConfigureSocket(SocketHandle s) {
    larecomp::online::NoSigpipe(s);
#ifdef _WIN32
    DWORD tv = kTimeoutMs;
#else
    timeval tv{kTimeoutMs / 1000, (kTimeoutMs % 1000) * 1000};
#endif
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
    int nodelay = 1;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
}

SocketHandle ConnectOnce(const sockaddr_in& addr) {
    SocketHandle s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == kNoSocket) return kNoSocket;
    ConfigureSocket(s);
    if (connect(s, reinterpret_cast<const sockaddr*>(&addr), int(sizeof(addr))) != 0) {
        CloseSocket(s);
        return kNoSocket;
    }
    return s;
}

SocketHandle OpenSocket(const std::string& host, uint16_t port, std::string* error) {
    EnsureWinsock();
    const std::string connect_host = larecomp::server_alias::ConnectHost(host);
    sockaddr_in addr{};
    bool from_cache = false;
    if (!ResolveIpv4(connect_host, port, false, &addr, &from_cache)) {
        *error = "cannot resolve " + host;
        return kNoSocket;
    }
    SocketHandle s = ConnectOnce(addr);
    if (s == kNoSocket && from_cache) {
        InvalidateDnsCache(connect_host, port);
        if (ResolveIpv4(connect_host, port, true, &addr, &from_cache)) {
            s = ConnectOnce(addr);
        }
    }
    if (s == kNoSocket) {
        *error = "cannot connect to " + host + ":" + std::to_string(port);
    }
    return s;
}

bool SendAll(SocketHandle s, const std::string& data) {
    size_t sent = 0;
    while (sent < data.size()) {
        const int n = int(send(s, data.data() + sent, int(data.size() - sent), larecomp::online::SendFlags()));
        if (n < 0) {
#ifndef _WIN32
            if (errno == EINTR) continue;
#endif
            return false;
        }
        if (n == 0) return false;
        sent += size_t(n);
    }
    return true;
}

std::string TrimHttp(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r')) --b;
    return s.substr(a, b - a);
}

std::string LowerHttp(std::string s) {
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool ParseUint64Strict(const std::string& s, uint64_t* out) {
    if (s.empty()) return false;
    uint64_t v = 0;
    for (unsigned char c : s) {
        if (c < '0' || c > '9') return false;
        const uint64_t d = uint64_t(c - '0');
        if (v > (std::numeric_limits<uint64_t>::max() - d) / 10) return false;
        v = v * 10 + d;
    }
    *out = v;
    return true;
}

bool HeaderHasToken(const std::string& lower_value, const char* token) {
    size_t pos = 0;
    while (pos < lower_value.size()) {
        size_t comma = lower_value.find(',', pos);
        if (comma == std::string::npos) comma = lower_value.size();
        if (TrimHttp(lower_value.substr(pos, comma - pos)) == token) return true;
        pos = comma + 1;
    }
    return false;
}

bool ParseHttpHeaders(const std::string& headers, uint64_t* content_length, bool* keep_alive,
                      std::string* error) {
    const size_t first_nl = headers.find("\r\n");
    const std::string status_line = first_nl == std::string::npos ? headers : headers.substr(0, first_nl);
    const bool is_http11 = status_line.rfind("HTTP/1.1 ", 0) == 0;
    const bool is_http10 = status_line.rfind("HTTP/1.0 ", 0) == 0;
    if (!is_http11 && !is_http10) {
        *error = "invalid HTTP response";
        return false;
    }
    const size_t sp = status_line.find(' ');
    const int status = sp == std::string::npos ? 0 : std::atoi(status_line.c_str() + sp + 1);
    if (status != 200) {
        *error = "server answered HTTP " + std::to_string(status);
        return false;
    }
    bool has_cl = false;
    bool conn_close = false;
    bool conn_keep_alive = false;
    size_t pos = first_nl == std::string::npos ? headers.size() : first_nl + 2;
    while (pos < headers.size()) {
        size_t nl = headers.find("\r\n", pos);
        if (nl == std::string::npos) nl = headers.size();
        const std::string line = headers.substr(pos, nl - pos);
        pos = nl + 2;
        const size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        const std::string name = LowerHttp(TrimHttp(line.substr(0, colon)));
        const std::string val = TrimHttp(line.substr(colon + 1));
        if (name == "content-length") {
            uint64_t parsed = 0;
            if (!ParseUint64Strict(val, &parsed)) {
                *error = "invalid Content-Length";
                return false;
            }
            *content_length = parsed;
            has_cl = true;
        } else if (name == "connection") {
            const std::string lv = LowerHttp(val);
            if (HeaderHasToken(lv, "close")) conn_close = true;
            if (HeaderHasToken(lv, "keep-alive")) conn_keep_alive = true;
        } else if (name == "transfer-encoding") {
            const std::string lv = LowerHttp(val);
            if (!lv.empty() && lv != "identity") {
                *error = "unsupported Transfer-Encoding";
                return false;
            }
        }
    }
    if (!has_cl) {
        *error = "no Content-Length";
        return false;
    }
    *keep_alive = !conn_close && (is_http11 || conn_keep_alive);
    return true;
}

class HttpPool {
public:
    HttpPool(std::string host, uint16_t port) : host_(std::move(host)), port_(port) {}
    HttpPool(const HttpPool&) = delete;
    HttpPool& operator=(const HttpPool&) = delete;
    ~HttpPool() {
        std::lock_guard<std::mutex> lk(mu_);
        for (SocketHandle s : idle_) CloseSocket(s);
        idle_.clear();
    }

    SocketHandle Acquire(bool* reused, std::string* error) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!idle_.empty()) {
                SocketHandle s = idle_.back();
                idle_.pop_back();
                *reused = true;
                return s;
            }
        }
        *reused = false;
        return OpenSocket(host_, port_, error);
    }

    void Release(SocketHandle s) {
        if (s == kNoSocket) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (idle_.size() < kMaxIdleConnsPerPool) {
            idle_.push_back(s);
        } else {
            CloseSocket(s);
        }
    }

    const std::string& host() const { return host_; }
    uint16_t port() const { return port_; }

private:
    std::string host_;
    uint16_t port_;
    std::mutex mu_;
    std::vector<SocketHandle> idle_;
};

// GET http://host:port/path over a keep-alive HTTP/1.1 connection pool, body
// handed to `sink` as it arrives (sink returns false to stop). Plain HTTP/1.1
// with Content-Length, which is what the relay sends; cleanly retries once on
// a fresh socket if a pooled idle connection was closed before any response
// bytes arrived.
bool HttpGetPooled(HttpPool& pool, const std::string& path,
                   const std::function<bool(const char*, size_t)>& sink, uint64_t* length,
                   std::string* error) {
    const std::string req =
        "GET " + path + " HTTP/1.1\r\nHost: " + pool.host() + "\r\nConnection: keep-alive\r\n\r\n";
    std::vector<char> buf(64 * 1024);

    for (int attempt = 0; attempt < 2; ++attempt) {
        bool reused = false;
        SocketHandle s = kNoSocket;
        if (attempt == 0) {
            s = pool.Acquire(&reused, error);
        } else {
            s = OpenSocket(pool.host(), pool.port(), error);
        }
        if (s == kNoSocket) return false;

        if (!SendAll(s, req)) {
            CloseSocket(s);
            if (reused && attempt == 0) continue;
            *error = "send failed";
            return false;
        }

        std::string head;
        uint64_t want = UINT64_MAX, got = 0;
        bool in_body = false, ok = true, keep_alive = false, extra_bytes = false;
        bool got_any_byte = false;
        for (;;) {
            const int n = int(recv(s, buf.data(), int(buf.size()), 0));
            if (n < 0) {
#ifndef _WIN32
                if (errno == EINTR) continue;
#endif
                break;
            }
            if (n == 0) break;
            got_any_byte = true;
            const char* p = buf.data();
            size_t left = size_t(n);
            if (!in_body) {
                head.append(p, left);
                const size_t end = head.find("\r\n\r\n");
                if (end == std::string::npos) {
                    if (head.size() > 16384) {
                        *error = "header too large";
                        ok = false;
                        break;
                    }
                    continue;
                }
                if (!ParseHttpHeaders(head.substr(0, end), &want, &keep_alive, error)) {
                    ok = false;
                    break;
                }
                if (length) *length = want;
                in_body = true;
                const size_t body_start = end + 4;
                if (body_start < head.size()) {
                    const size_t avail = head.size() - body_start;
                    const uint64_t need = want - got;
                    const size_t take = avail > need ? size_t(need) : avail;
                    if (avail > need) extra_bytes = true;
                    if (take > 0) {
                        got += take;
                        if (!sink(head.data() + body_start, take)) {
                            ok = false;
                            *error = "cancelled";
                            break;
                        }
                    }
                }
                head.clear();
            } else {
                const uint64_t need = want - got;
                const size_t take = left > need ? size_t(need) : left;
                if (left > need) extra_bytes = true;
                if (take > 0) {
                    got += take;
                    if (!sink(p, take)) {
                        ok = false;
                        *error = "cancelled";
                        break;
                    }
                }
            }
            if (in_body && got >= want) break;
        }

        const bool completed = ok && in_body && got == want;
        if (completed && keep_alive && !extra_bytes) {
            pool.Release(s);
            return true;
        }
        CloseSocket(s);
        if (!completed && !got_any_byte && reused && attempt == 0) {
            // Pooled idle socket was closed by peer before replying; retry fresh once.
            continue;
        }
        if (ok && !completed) {
            *error = in_body ? "connection closed early" : "no answer";
            ok = false;
        }
        return ok;
    }
    return false;
}

std::string UrlEncodePath(const std::string& p) {
    static const char* hex = "0123456789ABCDEF";
    std::string o;
    for (unsigned char c : p) {
        if (std::isalnum(c) || c == '/' || c == '-' || c == '_' || c == '.' || c == '~') {
            o += char(c);
        } else {
            o += '%';
            o += hex[c >> 4];
            o += hex[c & 15];
        }
    }
    return o;
}

}  // namespace

bool ModCheck::RequiredReady() const {
    for (const auto& m : mods)
        if (m.required && m.state != ModState::kInstalled) return false;
    return ok;
}

bool ModCheck::AllReady() const {
    for (const auto& m : mods)
        if (m.state != ModState::kInstalled) return false;
    return ok;
}

ModInfo ParseModInfo(const std::string& text) {
    ModInfo info;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) nl = text.size();
        std::string line = text.substr(pos, nl - pos);
        pos = nl + 1;
        const size_t eq = line.find('=');
        const size_t start = line.find_first_not_of(" \t\xEF\xBB\xBF");
        if (eq == std::string::npos || start == std::string::npos || line[start] == '#' || start >= eq) continue;
        std::string key = line.substr(start, eq - start);
        while (!key.empty() && (key.back() == ' ' || key.back() == '\t')) key.pop_back();
        std::string value;
        const size_t v = line.find_first_not_of(" \t", eq + 1);
        if (v == std::string::npos) continue;
        if (line[v] == '"') {
            for (size_t i = v + 1; i < line.size() && line[i] != '"'; ++i) {
                if (line[i] == '\\' && i + 1 < line.size()) {
                    const char e = line[++i];
                    value += e == 'n' ? '\n' : e;
                } else {
                    value += line[i];
                }
            }
        } else {
            value = line.substr(v);
            while (!value.empty() && (value.back() == '\r' || value.back() == ' ')) value.pop_back();
        }
        // Text from someone else: no control characters but newlines, capped.
        std::string clean;
        for (char c : value)
            if (static_cast<unsigned char>(c) >= 0x20 || c == '\n') clean += c;
        if (clean.size() > 600) clean.resize(600);
        if (key == "title") info.title = clean.substr(0, 64);
        else if (key == "description") info.description = clean;
        else if (key == "author") info.author = clean.substr(0, 48);
        else if (key == "version") info.version = clean.substr(0, 24);
        else if (key == "image") info.image = clean.substr(0, 120);
    }
    if (!info.image.empty() && !ValidModPath(info.image)) info.image.clear();
    return info;
}

ModInfo ReadLocalModInfo(const fs::path& mod_dir) {
    std::ifstream f(mod_dir / "mod.toml", std::ios::binary);
    if (!f) return {};
    std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (text.size() > 16384) text.resize(16384);
    return ParseModInfo(text);
}

std::vector<uint8_t> ReadLocalModImage(const fs::path& mod_dir, const ModInfo& info) {
    std::vector<uint8_t> out;
    if (info.image.empty()) return out;
    const fs::path p = LocalPath(mod_dir, info.image);
    std::error_code ec;
    const auto size = fs::file_size(p, ec);
    if (ec || size == 0 || size > kMaxImageBytes) return out;
    std::ifstream f(p, std::ios::binary);
    out.resize(size_t(size));
    if (!f.read(reinterpret_cast<char*>(out.data()), std::streamsize(size))) out.clear();
    return out;
}

int CompareVersions(const std::string& a, const std::string& b) {
    size_t i = 0, j = 0;
    while (i < a.size() || j < b.size()) {
        auto piece = [](const std::string& s, size_t& k) {
            const size_t start = k;
            while (k < s.size() && s[k] != '.' && s[k] != '-') ++k;
            std::string p = s.substr(start, k - start);
            if (k < s.size()) ++k;
            return p;
        };
        const std::string pa = piece(a, i), pb = piece(b, j);
        const bool na = !pa.empty() && std::all_of(pa.begin(), pa.end(), [](char c) { return std::isdigit(static_cast<unsigned char>(c)); });
        const bool nb = !pb.empty() && std::all_of(pb.begin(), pb.end(), [](char c) { return std::isdigit(static_cast<unsigned char>(c)); });
        if (na && nb) {
            const unsigned long long x = std::strtoull(pa.c_str(), nullptr, 10);
            const unsigned long long y = std::strtoull(pb.c_str(), nullptr, 10);
            if (x != y) return x < y ? -1 : 1;
        } else if (pa != pb) {
            return pa < pb ? -1 : 1;
        }
    }
    return 0;
}

std::string FormatBytes(uint64_t b) {
    char out[32];
    if (b >= (1ull << 30))
        std::snprintf(out, sizeof(out), "%.1f GB", double(b) / double(1ull << 30));
    else if (b >= (1ull << 20))
        std::snprintf(out, sizeof(out), "%.1f MB", double(b) / double(1ull << 20));
    else
        std::snprintf(out, sizeof(out), "%.0f KB", double(b) / 1024.0);
    return out;
}

ModCheck CheckServerMods(const std::string& host, uint16_t http_port, bool with_info, bool with_images,
                         const fs::path& models_dir) {
    ModCheck check;
    HttpPool pool(host, http_port);
    std::string text;
    uint64_t length = 0;
    if (!HttpGetPooled(pool, kModManifestPath,
                       [&](const char* d, size_t n) {
                           text.append(d, n);
                           return text.size() <= kMaxManifestBytes;
                       },
                       &length, &check.error))
        return check;

    // Keyed without letter case: on Windows two names that differ only in case are
    // one folder, and two paths one file.
    std::map<std::string, size_t> index;
    std::set<std::string> taken_paths;
    uint64_t total = 0;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) nl = text.size();
        std::vector<std::string> f;
        size_t a = pos;
        while (a <= nl) {
            size_t t = text.find('\t', a);
            if (t == std::string::npos || t > nl) t = nl;
            f.push_back(text.substr(a, t - a));
            a = t + 1;
        }
        pos = nl + 1;
        if (f.size() == 5 && f[0] == "mod") {
            if (!ValidModName(f[1]) || index.count(FoldAscii(f[1])) || int(check.mods.size()) >= kMaxMods)
                continue;
            ServerMod m;
            m.name = f[1];
            m.required = f[2] == "1";
            index[FoldAscii(m.name)] = check.mods.size();
            check.mods.push_back(std::move(m));
        } else if (f.size() == 5 && f[0] == "file") {
            auto it = index.find(FoldAscii(f[1]));
            if (it == index.end() || !ValidModPath(f[2]) ||
                !taken_paths.insert(it->first + "/" + FoldAscii(f[2])).second) {
                LARECOMP_APP_WARN("[browser] server mod file rejected: {}/{}", f[1], f[2]);
                continue;
            }
            ModFile mf;
            mf.path = f[2];
            mf.bytes = std::strtoull(f[3].c_str(), nullptr, 10);
            mf.hash = std::strtoull(f[4].c_str(), nullptr, 16);
            if (mf.bytes > kMaxFileBytes || total + mf.bytes > kMaxTotalBytes) {
                check.error = "the server's mods are larger than this game accepts";
                return check;
            }
            total += mf.bytes;
            check.mods[it->second].files.push_back(std::move(mf));
        }
    }

    const fs::path models = models_dir.empty() ? ModelsDir() : models_dir;
    for (auto& m : check.mods) {
        const fs::path dir = models / FromUtf8(m.name);
        std::error_code ec;
        const bool exists = fs::is_directory(dir, ec);
        for (auto& f : m.files) {
            m.bytes += f.bytes;
            f.have = exists && LocalFileMatches(LocalPath(dir, f.path), f);
            if (!f.have) m.need_bytes += f.bytes;
        }
        m.state = m.need_bytes == 0 && exists ? ModState::kInstalled : exists ? ModState::kOutdated : ModState::kMissing;
    }
    if (with_info) {
        auto find_file = [](const ServerMod& m, const std::string& path) -> const ModFile* {
            for (const auto& f : m.files)
                if (f.path == path) return &f;
            return nullptr;
        };
        std::vector<size_t> todo;
        todo.reserve(check.mods.size());
        for (size_t i = 0; i < check.mods.size(); ++i) {
            const ModFile* toml = find_file(check.mods[i], "mod.toml");
            if (toml && toml->bytes <= 16384) todo.push_back(i);
        }
        auto fetch_one = [&](size_t idx) {
            ServerMod& m = check.mods[idx];
            std::string body, err;
            if (!HttpGetPooled(pool, std::string(kModFilePrefix) + UrlEncodePath(m.name + "/mod.toml"),
                               [&](const char* d, size_t n) {
                                   body.append(d, n);
                                   return body.size() <= 16384;
                               },
                               nullptr, &err))
                return;
            m.info = ParseModInfo(body);
            const ModFile* img = m.info.image.empty() ? nullptr : find_file(m, m.info.image);
            if (!with_images || !img || img->bytes > kMaxImageBytes) return;
            std::vector<uint8_t> bytes;
            if (HttpGetPooled(pool, std::string(kModFilePrefix) + UrlEncodePath(m.name + "/" + img->path),
                              [&](const char* d, size_t n) {
                                  bytes.insert(bytes.end(), d, d + n);
                                  return bytes.size() <= kMaxImageBytes;
                              },
                              nullptr, &err))
                m.image = std::move(bytes);
        };
        if (todo.size() == 1) {
            fetch_one(todo[0]);
        } else if (todo.size() > 1) {
            const size_t workers_n = std::min(kMaxInfoWorkers, todo.size());
            std::atomic<size_t> next{0};
            std::vector<std::thread> workers;
            workers.reserve(workers_n);
            for (size_t w = 0; w < workers_n; ++w) {
                workers.emplace_back([&] {
                    for (;;) {
                        const size_t pos = next.fetch_add(1, std::memory_order_relaxed);
                        if (pos >= todo.size()) break;
                        fetch_one(todo[pos]);
                    }
                });
            }
            for (auto& t : workers) t.join();
        }
    }
    check.ok = true;
    return check;
}

// ------------------------------------------------------------ download ---

struct ModDownload::State {
    mutable std::mutex mutex;
    Progress progress;
    std::atomic<bool> cancel{false};
};

namespace {

void SetProgress(ModDownload::State& st, const std::function<void(ModDownload::Progress&)>& fn) {
    std::lock_guard<std::mutex> lk(st.mutex);
    fn(st.progress);
}

bool DownloadMod(const std::string& host, uint16_t port, const ServerMod& mod, ModDownload::State& st,
                 const fs::path& models, std::string& error) {
    std::error_code ec;
    const auto root = fs::absolute(models, ec);
    if (ec) {
        error = "Cannot resolve the mod folder (" + ec.message() + ").";
        return false;
    }
    const auto final_dir = root / FromUtf8(mod.name);
    download::SweepStaleModDownloads(root, mod.name);
    error = download::RestorePendingMod(final_dir);
    if (!error.empty()) return false;

    download::ModDownloadAttempt attempt(final_dir, ec);
    if (ec) {
        error = "Cannot create download staging for " + mod.name + " (" + ec.message() + ").";
        return false;
    }
    HttpPool pool(host, port);
    for (const auto& f : mod.files) {
        if (st.cancel.load()) {
            error = "cancelled";
            return false;
        }
        attempt.NoteActivity();
        const auto dst = LocalPath(attempt.StagedDir(), f.path);
        fs::create_directories(dst.parent_path(), ec);
        if (ec) {
            error = "Cannot create " + Utf8(dst.parent_path()) + " (" + ec.message() + ").";
            return false;
        }
        SetProgress(st, [&](ModDownload::Progress& p) { p.current = mod.name + "/" + f.path; });
        if (f.have) {
            // Verify the copy because the active file may have changed since the manifest check.
            if (fs::copy_file(LocalPath(final_dir, f.path), dst, fs::copy_options::none, ec) &&
                fs::file_size(dst, ec) == f.bytes && !ec && ReadFileHash(dst) == f.hash) {
                SetProgress(st, [&](ModDownload::Progress& p) { p.done += f.bytes; });
                continue;
            }
            fs::remove(dst, ec);
            if (ec) {
                error = "Cannot discard the incomplete copy at " + Utf8(dst) + " (" + ec.message() + ").";
                return false;
            }
        }
        std::ofstream out(dst, std::ios::binary | std::ios::trunc);
        if (!out) {
            error = "Cannot write " + Utf8(dst) + ".";
            return false;
        }
        Fnv1a64 h;
        uint64_t got = 0;
        const bool ok = HttpGetPooled(
            pool, std::string(kModFilePrefix) + UrlEncodePath(mod.name + "/" + f.path),
            [&](const char* d, size_t n) {
                if (st.cancel.load() || got + n > f.bytes) return false;
                attempt.NoteActivity();
                out.write(d, std::streamsize(n));
                h.Add(d, n);
                got += n;
                SetProgress(st, [&](ModDownload::Progress& p) { p.done += n; });
                return bool(out);
            },
            nullptr, &error);
        out.close();
        if (!out) {
            error = "Cannot finish writing " + Utf8(dst) + ".";
            return false;
        }
        if (!ok) return false;
        if (got != f.bytes || h.h != f.hash) {
            error = mod.name + "/" + f.path + " arrived damaged (size or hash differ)";
            return false;
        }
    }
    if (st.cancel.load()) {
        error = "cancelled";
        return false;
    }
    error = download::PublishDownloadedMod(attempt, final_dir);
    if (!error.empty()) return false;
    LARECOMP_APP_INFO("[browser] mod {} installed ({} files, {})", mod.name, mod.files.size(), FormatBytes(mod.bytes));
    return true;
}

}  // namespace

ModDownload::ModDownload(std::string host, uint16_t http_port, std::vector<ServerMod> mods, fs::path models_dir)
    : state_(std::make_shared<State>()) {
    uint64_t total = 0;
    for (const auto& m : mods) total += m.bytes;
    state_->progress.total = total;
    auto st = state_;
    std::thread([st, host = std::move(host), http_port, mods = std::move(mods), models_dir = std::move(models_dir)] {
        std::string error;
        bool ok = true;
        for (const auto& m : mods) {
            const fs::path models = models_dir.empty() ? ModelsDir() : models_dir;
            if (!DownloadMod(host, http_port, m, *st, models, error)) {
                ok = false;
                break;
            }
        }
        if (!ok) LARECOMP_APP_WARN("[browser] mod download failed: {}", error);
        SetProgress(*st, [&](Progress& p) {
            p.finished = true;
            p.failed = !ok;
            p.error = error;
        });
    }).detach();
}

ModDownload::~ModDownload() { state_->cancel.store(true); }

void ModDownload::Cancel() { state_->cancel.store(true); }

ModDownload::Progress ModDownload::Get() const {
    std::lock_guard<std::mutex> lk(state_->mutex);
    return state_->progress;
}

}  // namespace larecomp::browser
