#pragma once

// Portable socket / Winsock2 helpers split out of win_compat.hpp.
// Included automatically when EXTENSA_WIN_COMPAT_NET is defined before win_compat.hpp,
// or include directly in networking translation units.

#ifndef EXTENSA_WIN_COMPAT_NET
#define EXTENSA_WIN_COMPAT_NET 1
#endif

#include "extensa/core/win_compat.hpp"

#ifndef EXTENSA_WIN_NET_BODY_INCLUDED
#define EXTENSA_WIN_NET_BODY_INCLUDED 1

namespace extensa::compat {

// ---------------------------------------------------------------------------
// Networking / Winsock2 compatibility (only enabled with EXTENSA_WIN_COMPAT_NET)
// ---------------------------------------------------------------------------

#ifdef EXTENSA_WIN_COMPAT_NET

#ifdef _WIN32
struct WsaGuard {
    bool ok{false};
    WsaGuard() {
        WSADATA wsa{};
        ok = (::WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
    }
    ~WsaGuard() {
        if (ok) ::WSACleanup();
    }
    WsaGuard(const WsaGuard&) = delete;
    WsaGuard& operator=(const WsaGuard&) = delete;
};

inline bool ensure_sockets_initialized() {
    static WsaGuard guard;
    return guard.ok;
}
#else
inline bool ensure_sockets_initialized() { return true; }
#endif

inline int socket_last_error() {
#ifdef _WIN32
    return ::WSAGetLastError();
#else
    return errno;
#endif
}

inline bool socket_err_is_eintr(int err_code) {
#ifdef _WIN32
    return err_code == WSAEINTR;
#else
    return err_code == EINTR;
#endif
}

inline bool socket_err_is_wouldblock(int err_code) {
#ifdef _WIN32
    return err_code == WSAEWOULDBLOCK;
#else
    return err_code == EAGAIN || err_code == EWOULDBLOCK;
#endif
}

inline std::string socket_error_string(int err_code) {
#ifdef _WIN32
    return win32_error_string(static_cast<DWORD>(err_code));
#else
    return std::strerror(err_code);
#endif
}

inline void close_socket(socket_t s) {
    if (s == kInvalidSocket) return;
#ifdef _WIN32
    ::closesocket(static_cast<SOCKET>(s));
#else
    ::close(s);
#endif
}

// Half-close: tells the peer that no more data will follow. Data already sent is still delivered.
inline void socket_shutdown_send(socket_t s) {
#ifdef _WIN32
    ::shutdown(static_cast<SOCKET>(s), SD_SEND);
#else
    ::shutdown(s, SHUT_WR);
#endif
}

inline ssize_t socket_send(socket_t s, const void* buf, size_t len) {
#ifdef _WIN32
    const int chunk = static_cast<int>(std::min<size_t>(len, static_cast<size_t>(INT_MAX)));
    return static_cast<ssize_t>(::send(static_cast<SOCKET>(s), static_cast<const char*>(buf), chunk, 0));
#else
    return ::send(s, buf, len, MSG_NOSIGNAL);
#endif
}

inline ssize_t socket_recv(socket_t s, void* buf, size_t len, int flags = 0) {
#ifdef _WIN32
    const int chunk = static_cast<int>(std::min<size_t>(len, static_cast<size_t>(INT_MAX)));
    return static_cast<ssize_t>(::recv(static_cast<SOCKET>(s), static_cast<char*>(buf), chunk, flags));
#else
    return ::recv(s, buf, len, flags);
#endif
}

inline void set_reuse_addr(socket_t s) {
    int opt = 1;
#ifdef _WIN32
    ::setsockopt(static_cast<SOCKET>(s), SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));
#else
    ::setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
#endif
}

inline void set_tcp_nodelay(socket_t s) {
    int nodelay = 1;
#ifdef _WIN32
    ::setsockopt(static_cast<SOCKET>(s), IPPROTO_TCP, TCP_NODELAY,
                 reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
#else
    ::setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
#endif
}

inline void set_socket_timeout_ms(socket_t s, int opt_name, uint32_t timeout_ms) {
#ifdef _WIN32
    const DWORD ms = static_cast<DWORD>(timeout_ms);
    ::setsockopt(static_cast<SOCKET>(s), SOL_SOCKET, opt_name, reinterpret_cast<const char*>(&ms), sizeof(ms));
#else
    timeval tv{};
    tv.tv_sec = static_cast<time_t>(timeout_ms / 1000u);
    tv.tv_usec = static_cast<suseconds_t>((timeout_ms % 1000u) * 1000u);
    ::setsockopt(s, SOL_SOCKET, opt_name, &tv, sizeof(tv));
#endif
}

// Poll a single socket for readability (POLLIN). Returns >0 if ready, 0 on timeout, <0 on error.
inline int socket_poll_read(socket_t s, int timeout_ms) {
#ifdef _WIN32
    WSAPOLLFD pfd{};
    pfd.fd = static_cast<SOCKET>(s);
    pfd.events = POLLRDNORM;
    return ::WSAPoll(&pfd, 1, timeout_ms);
#else
    pollfd pfd{};
    pfd.fd = s;
    pfd.events = POLLIN;
    return ::poll(&pfd, 1, timeout_ms);
#endif
}

// Non-blocking peer disconnect check.
inline bool socket_is_disconnected(socket_t s) {
    if (s == kInvalidSocket) return true;
#ifdef _WIN32
    // Note: WSAPoll rejects POLLHUP/POLLERR in .events with WSAEINVAL; they are always returned in .revents.
    WSAPOLLFD pfd{};
    pfd.fd = static_cast<SOCKET>(s);
    pfd.events = POLLRDNORM;
    int rc = 0;
    do {
        rc = ::WSAPoll(&pfd, 1, 0);
    } while (rc < 0 && ::WSAGetLastError() == WSAEINTR);
    if (rc < 0) return true;
    if (rc == 0) return false;

    if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
        return true;
    }
    if ((pfd.revents & POLLRDNORM) != 0) {
        u_long nb = 1;
        if (::ioctlsocket(static_cast<SOCKET>(s), FIONBIO, &nb) != 0) return true;
        char b = 0;
        const int n = ::recv(static_cast<SOCKET>(s), &b, 1, MSG_PEEK);
        const int werr = (n < 0) ? ::WSAGetLastError() : 0;
        nb = 0;
        if (::ioctlsocket(static_cast<SOCKET>(s), FIONBIO, &nb) != 0) return true;
        if (n == 0) return true;
        if (n < 0 && werr != WSAEWOULDBLOCK && werr != WSAEINTR) {
            return true;
        }
    }
    return false;
#else
    pollfd pfd{};
    pfd.fd = s;
    pfd.events = POLLIN | POLLHUP | POLLERR
#ifdef POLLRDHUP
                 | POLLRDHUP
#endif
        ;
    int rc = 0;
    do {
        rc = ::poll(&pfd, 1, 0);
    } while (rc < 0 && errno == EINTR);
    if (rc < 0) return true;
    if (rc == 0) return false;

    short disconnect_mask = POLLERR | POLLHUP | POLLNVAL;
#ifdef POLLRDHUP
    disconnect_mask |= POLLRDHUP;
#endif
    if ((pfd.revents & disconnect_mask) != 0) {
        return true;
    }
    if ((pfd.revents & POLLIN) != 0) {
        char b = 0;
        const ::ssize_t n = ::recv(s, &b, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return true;
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
            return true;
        }
    }
    return false;
#endif
}

// Create a connected pair of stream sockets (AF_UNIX socketpair on POSIX, loopback TCP pair on Windows).
inline bool create_socket_pair(socket_t out[2]) {
    out[0] = kInvalidSocket;
    out[1] = kInvalidSocket;
    if (!ensure_sockets_initialized()) return false;
#ifdef _WIN32
    SOCKET listener = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (listener == INVALID_SOCKET) return false;

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    if (::bind(listener, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
        ::listen(listener, 1) != 0) {
        ::closesocket(listener);
        return false;
    }
    int addr_len = sizeof(addr);
    if (::getsockname(listener, reinterpret_cast<sockaddr*>(&addr), &addr_len) != 0) {
        ::closesocket(listener);
        return false;
    }

    SOCKET client = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (client == INVALID_SOCKET) {
        ::closesocket(listener);
        return false;
    }
    if (::connect(client, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::closesocket(client);
        ::closesocket(listener);
        return false;
    }

    SOCKET server = ::accept(listener, nullptr, nullptr);
    ::closesocket(listener);
    if (server == INVALID_SOCKET) {
        ::closesocket(client);
        return false;
    }

    out[0] = static_cast<socket_t>(server);
    out[1] = static_cast<socket_t>(client);
    set_tcp_nodelay(out[0]);
    set_tcp_nodelay(out[1]);
    return true;
#else
    int fds[2] = {-1, -1};
    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) return false;
    out[0] = fds[0];
    out[1] = fds[1];
    return true;
#endif
}

#endif  // EXTENSA_WIN_COMPAT_NET

}  // namespace extensa::compat
#endif  // EXTENSA_WIN_NET_BODY_INCLUDED
