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

#ifndef TRITONROUTE_REFERENCE_DEF_H
#define TRITONROUTE_REFERENCE_DEF_H

#include <cstdio>
#include <memory>
#include <string>

namespace fr::io {

struct CloseFile {
  void operator()(FILE* file) const noexcept { std::fclose(file); }
};
using FileHandle = std::unique_ptr<FILE, CloseFile>;

// TA, DR and the connectivity dump serially reread the same DEF. If the
// router adds vias, an unlinked temporary stream holds the augmented layout.
class ReferenceDef {
 public:
  ReferenceDef(const std::string& input, const std::string& output)
      : inputPath(input), scratchName(output + ".ref") {}

  const std::string& original() const { return inputPath; }
  const std::string& name() const { return generated ? scratchName : inputPath; }

  // The returned streams are borrowed. read() positions regular files at
  // the beginning and preserves the legacy sequential STDIN convention.
  FILE* createTemporary();
  FILE* read();

 private:
  std::string inputPath;
  std::string scratchName;
  FileHandle stream;
  bool generated = false;
};

} // namespace fr::io

#endif
