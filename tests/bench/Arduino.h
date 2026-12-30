#pragma once
#include <cstdint>
#include <cstdio>
#include <string>

inline uint32_t millis() { return 0; }
inline void enableLoopWDT() {}
struct HostSerial {
  std::string out;
  void begin(int) {}
  int available() { return 0; }
  int read() { return -1; }
  template<typename... Args>
  void printf(const char *format, Args... args) {
    char text[96];
    std::snprintf(text,sizeof text,format,args...);
    out+=text;
  }
};
inline HostSerial Serial;
