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

#include <iostream>
#include "gc/FlexGC.h"

using namespace std;
using namespace fr;

void FlexGCWorker::patchMetalShape() {
  pwires.clear();
  clearMarkers();

  checkMetalShape();

  patchMetalShape_helper();

  clearMarkers();
}

// loop through violation and patch C5 enclosure minStep for GF14
void FlexGCWorker::patchMetalShape_helper() {
  vector<drConnFig*> results;
  for (auto &marker: markers) {
    results.clear();
    if (marker->getConstraint()->typeId() != frConstraintTypeEnum::frcMinStepConstraint) {
      continue;
    }
    auto lNum = marker->getLayerNum();
    if (lNum != 10) {
      continue;
    }

    // bool isPatchable = false;
    // TODO: check whether there is empty space for patching
    // isPatchable = true;

    frBox markerBBox;
    frPoint origin;
    frPoint patchLL, patchUR;
    drNet* net = nullptr;
    auto &workerRegionQuery = getDRWorker()->getWorkerRegionQuery();
    marker->getBBox(markerBBox);
    frPoint markerCenter((markerBBox.left() + markerBBox.right()) / 2, (markerBBox.bottom() + markerBBox.top()) / 2);
    workerRegionQuery.query(markerBBox, lNum, results);
    for (auto &connFig: results) {
      if (connFig->typeId() != drcVia) {
        continue;
      }
      auto obj = static_cast<drVia*>(connFig);
      if (obj->getNet()->getFrNet() != *(marker->getSrcs().begin())) {
        continue;
      }
      if (obj->getViaDef()->getLayer1Num() == lNum) {
        obj->getOrigin(origin);
        if (origin.x() != markerCenter.x() && origin.y() != markerCenter.y()) {
          continue;
        }
        net = obj->getNet();
        break;
      }
    }

    if (!net) {
      continue;
    }

    // calculate patch location
    gtl::rectangle_data<frCoord> markerRect(markerBBox.left(), markerBBox.bottom(), markerBBox.right(), markerBBox.top());
    gtl::point_data<frCoord> boostOrigin(origin.x(), origin.y());
    gtl::encompass(markerRect, boostOrigin);
    patchLL.set(gtl::xl(markerRect) - origin.x(), gtl::yl(markerRect) - origin.y());
    patchUR.set(gtl::xh(markerRect) - origin.x(), gtl::yh(markerRect) - origin.y());

    auto patch = make_unique<drPatchWire>();
    patch->setLayerNum(lNum);
    patch->setOrigin(origin);
    frBox box(frBox(patchLL, patchUR));
    patch->setOffsetBox(box);
    patch->addToNet(net);

    if (!net) {
      cout << "Warning: attempting to add patch with no drNet\n";
    }

    pwires.push_back(std::move(patch));
  }
}

int FlexGCWorker::main() {
  //printMarker = true;
  // minStep patching for GF14
  if (surgicalFixEnabled && getDRWorker() && getDesign()->getTech()->isGF14()) {
    patchMetalShape();
  }
  // incremental updates
  if (!modifiedDRNets.empty() || !pwires.empty()) {
    updateGCWorker();
  }
  // clear existing markers
  clearMarkers();
  // check LEF58CornerSpacing
  checkMetalCornerSpacing();
  // check Short, NSMet, MetSpc based on max rectangles
  checkMetalSpacing();
  // check MinWid, MinStp, RectOnly based on polygon
  checkMetalShape();
  // check eolSpc based on polygon
  checkMetalEndOfLine();
  // check CShort, cutSpc
  checkCutSpacing();
  return 0;
}
