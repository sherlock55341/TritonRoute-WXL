/* Authors: Lutong Wang and Bangqi Xu */
/*
 * Copyright (c) 2019, The Regents of the University of California
 * All rights reserved.
 * 
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *     * Redistributions of source code must retain the above copyright
 *       notice, this list of conditions and the following disclaimer.
 *     * Redistributions in binary form must reproduce the above copyright
 *       notice, this list of conditions and the following disclaimer in the
 *       documentation and/or other materials provided with the distribution.
 *     * Neither the name of the University nor the
 *       names of its contributors may be used to endorse or promote products
 *       derived from this software without specific prior written permission.
 * 
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE REGENTS BE LIABLE FOR ANY
 * DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 * (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 * LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
 * ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include "io/ReferenceDef.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <system_error>
#include <unistd.h>

namespace fr::io {

FILE* ReferenceDef::createTemporary() {
  // Prefer the historical filename, but never truncate an existing file.
  std::string path = scratchName;
  int fd = open(path.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
  if (fd < 0 && (errno == EEXIST || errno == ENAMETOOLONG)) {
    const auto slash = path.rfind('/');
    path = (slash == std::string::npos ? "" : path.substr(0, slash + 1)) + ".tritonroute-ref-XXXXXX";
    fd = mkstemp(path.data());
  }
  if (fd < 0) {
    throw std::system_error(errno, std::generic_category(), "Cannot create reference DEF " + path);
  }
  // Legacy routing stages may call exit(). Unlink before returning the
  // stream so the OS reclaims the scratch file on every process exit.
  if (unlink(path.c_str()) != 0) {
    const int error = errno;
    close(fd);
    throw std::system_error(error, std::generic_category(), "Cannot unlink reference DEF " + path);
  }
  FILE* file = fdopen(fd, "w+");
  if (!file) {
    const int error = errno;
    close(fd);
    throw std::system_error(error, std::generic_category(), "Cannot open reference DEF " + path);
  }
  stream.reset(file);
  scratchName.swap(path);
  generated = true;
  return file;
}

FILE* ReferenceDef::read() {
  if (stream) {
    if (std::fseek(stream.get(), 0, SEEK_SET) != 0) {
      throw std::system_error(errno, std::generic_category(), "Cannot rewind DEF " + name());
    }
  } else if (inputPath == "STDIN") {
    return stdin;
  } else {
    stream.reset(std::fopen(inputPath.c_str(), "r"));
    if (!stream) {
      throw std::system_error(errno, std::generic_category(), "Cannot read DEF " + inputPath);
    }
  }
  return stream.get();
}

} // namespace fr::io
