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

#include "db/obj/frInst.h"
#include "frBlock.h"
using namespace fr;

namespace {

// Reference bounds and placement offsets are in DBU. Keep the oriented
// lower-left shift even when PA asks for a translation-only transform.
void adjustForReferenceBounds(frTransform& placement, const frBox& bounds, bool noOrient) {
  frPoint origin = bounds.lowerLeft();
  origin.transform(frTransform(0, 0, placement.orient()));
  placement.set(placement.xOffset() + origin.x(), placement.yOffset() + origin.y());
  if (noOrient) {
    placement.set(frOrient(frcR0));
  } else {
    frPoint upperRight = bounds.upperRight();
    placement.updateXform(upperRight);
  }
}

} // namespace

void frInst::getBBox(frBox& box) const {
  getRefBlock()->getBBox(box);
  frTransform placement;
  getTransform(placement);
  adjustForReferenceBounds(placement, box, false);
  box.transform(placement);
}

void frInst::getBoundaryBBox(frBox& box) const {
  getRefBlock()->getBoundaryBBox(box);
  frTransform placement;
  getTransform(placement);
  adjustForReferenceBounds(placement, box, false);
  box.transform(placement);
}

void frInst::getUpdatedXform(frTransform& placement, bool noOrient) const {
  getTransform(placement);
  frBox bounds;
  getRefBlock()->getBoundaryBBox(bounds);
  adjustForReferenceBounds(placement, bounds, noOrient);
}
