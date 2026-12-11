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

#include <string>

namespace fr::io {

// TA and DR copy layout records from the input DEF. When pin access needs
// generated vias, both writers read a temporary DEF containing those vias.
class ReferenceDef {
 public:
  ReferenceDef(const std::string& input, const std::string& output)
      : inputPath(input), preferredPath(output + ".ref") {}
  ~ReferenceDef();
  ReferenceDef(const ReferenceDef&) = delete;
  ReferenceDef& operator=(const ReferenceDef&) = delete;

  const std::string& original() const { return inputPath; }
  const std::string& path() const { return temporaryPath.empty() ? inputPath : temporaryPath; }
  const std::string& createTemporary();

 private:
  std::string inputPath;
  std::string preferredPath;
  std::string temporaryPath;
};

} // namespace fr::io

#endif
