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

#include "dr/FlexDR.h"
#include <algorithm>

using namespace std;
using namespace fr;

void FlexDRWorker::initNet_termGenAp_new(drPin* dPin) {
  using namespace boost::polygon::operators;

  //bool enableOutput = true;
  auto routeBox = getRouteBox();
  Rectangle routeRect(routeBox.left(), routeBox.bottom(), routeBox.right(), routeBox.top());
  Point routeRectCenter;
  center(routeRectCenter, routeRect);

  auto dPinTerm = dPin->getFrTerm();
  if (dPinTerm->typeId() == frcInstTerm) {
    auto instTerm = static_cast<frInstTerm*>(dPinTerm);
    auto inst = instTerm->getInst();
    frTransform xform;
    inst->getUpdatedXform(xform);

    for (auto &uPin:instTerm->getTerm()->getPins()) {
      auto pin = uPin.get();
      for (auto &uPinFig: pin->getFigs()) {
        auto pinFig = uPinFig.get();
        // horizontal tracks == yLocs
        std::set<frCoord> xLocs, yLocs;
        if (pinFig->typeId() == frcRect) {
          auto rpinRect = static_cast<frRect*>(pinFig);
          frLayerNum currLayerNum = rpinRect->getLayerNum();
          if (getTech()->getLayer(currLayerNum)->getType() != frLayerTypeEnum::ROUTING) {
            continue;
          }
          frRect instPinRect(*rpinRect);
          instPinRect.move(xform);
          frBox instPinRectBBox;
          instPinRect.getBBox(instPinRectBBox);
          Rectangle pinRect(instPinRectBBox.left(), instPinRectBBox.bottom(), instPinRectBBox.right(), instPinRectBBox.top());
          if (!boost::polygon::intersect(pinRect, routeRect)) {
            continue;
          }
          // pinRect now equals intersection of pinRect and routeRect
          auto currPrefRouteDir = getTech()->getLayer(currLayerNum)->getDir();
          // get intersecting tracks if any
          if (currPrefRouteDir == frcHorzPrefRoutingDir) {
            getTrackLocs(true, currLayerNum, yl(pinRect), yh(pinRect), yLocs);
            if (currLayerNum + 2 <= getDesign()->getTech()->getTopLayerNum()) {
              getTrackLocs(false, currLayerNum + 2, xl(pinRect), xh(pinRect), xLocs);
            } else if (currLayerNum - 2 >= getDesign()->getTech()->getBottomLayerNum()) {
              getTrackLocs(false, currLayerNum - 2, xl(pinRect), xh(pinRect), xLocs);
            } else {
              getTrackLocs(false, currLayerNum, xl(pinRect), xh(pinRect), xLocs);
            }
          } else {
            getTrackLocs(false, currLayerNum, xl(pinRect), xh(pinRect), xLocs);
            if (currLayerNum + 2 <= getDesign()->getTech()->getTopLayerNum()) {
              getTrackLocs(false, currLayerNum + 2, yl(pinRect), yh(pinRect), yLocs);
            } else if (currLayerNum - 2 >= getDesign()->getTech()->getBottomLayerNum()) {
              getTrackLocs(false, currLayerNum - 2, yl(pinRect), yh(pinRect), yLocs);
            } else {
              getTrackLocs(false, currLayerNum, yl(pinRect), yh(pinRect), yLocs);
            }
          }
          // gen new temp on-track access point if any
          if (!xLocs.empty() && !yLocs.empty()) {
            // TODO: update access pattern information as needed
            auto uap = std::make_unique<drAccessPattern>();
            auto xLoc =*(xLocs.begin());
            auto yLoc =*(yLocs.begin());
            frPoint pt(xLoc, yLoc);
            uap->setBeginLayerNum(currLayerNum);
            uap->setPoint(pt);
            // prevent unchecked planar access
            vector<bool> validAccess(6, true);
            validAccess[5] = false;
            if (currLayerNum == VIA_ACCESS_LAYERNUM) {
              validAccess[0] = false;
              validAccess[1] = false;
              validAccess[2] = false;
              validAccess[3] = false;
            }
            uap->setValidAccess(validAccess);
            uap->setOnTrack(false, true);
            uap->setOnTrack(false, false);
            uap->setPin(dPin);
            // any non-zero value works
            uap->setPinCost(7);
            // to resolve temp AP end seg minArea patch problem
            // frCoord reqArea = 0;
            auto minAreaConstraint = getDesign()->getTech()->getLayer(currLayerNum)->getAreaConstraint();
            if (minAreaConstraint) {
              auto reqArea = minAreaConstraint->getMinArea();
              uap->setBeginArea(reqArea);
            }

            if (!isInitDR() || (xLoc != xh(routeRect) && yLoc != yh(routeRect))) {
              dPin->addAccessPattern(uap);
              break;
            }
          }
        } else {
          cout << "Error: initNet_termGenAp_new unsupported pinFig\n";
        }
      }

      // no on-track temp ap found
      for (auto &uPinFig: pin->getFigs()) {
        auto pinFig = uPinFig.get();
        // horizontal tracks == yLocs
        std::set<frCoord> xLocs, yLocs;
        if (pinFig->typeId() == frcRect) {
          auto rpinRect = static_cast<frRect*>(pinFig);
          frLayerNum currLayerNum = rpinRect->getLayerNum();
          if (getTech()->getLayer(currLayerNum)->getType() != frLayerTypeEnum::ROUTING) {
            continue;
          }
          frRect instPinRect(*rpinRect);
          instPinRect.move(xform);
          frBox instPinRectBBox;
          instPinRect.getBBox(instPinRectBBox);
          Rectangle pinRect(instPinRectBBox.left(), instPinRectBBox.bottom(), instPinRectBBox.right(), instPinRectBBox.top());
          if (!boost::polygon::intersect(pinRect, routeRect)) {
            continue;
          }
          // pinRect now equals intersection of pinRect and routeRect
          auto currPrefRouteDir = getTech()->getLayer(currLayerNum)->getDir();
          // get intersecting tracks if any
          if (currPrefRouteDir == frcHorzPrefRoutingDir) {
            getTrackLocs(true, currLayerNum, yl(pinRect), yh(pinRect), yLocs);
            if (currLayerNum + 2 <= getDesign()->getTech()->getTopLayerNum()) {
              getTrackLocs(false, currLayerNum + 2, xl(pinRect), xh(pinRect), xLocs);
            } else if (currLayerNum - 2 >= getDesign()->getTech()->getBottomLayerNum()) {
              getTrackLocs(false, currLayerNum - 2, xl(pinRect), xh(pinRect), xLocs);
            } else {
              getTrackLocs(false, currLayerNum, xl(pinRect), xh(pinRect), xLocs);
            }
          } else {
            getTrackLocs(false, currLayerNum, xl(pinRect), xh(pinRect), xLocs);
            if (currLayerNum + 2 <= getDesign()->getTech()->getTopLayerNum()) {
              getTrackLocs(false, currLayerNum + 2, yl(pinRect), yh(pinRect), yLocs);
            } else if (currLayerNum - 2 >= getDesign()->getTech()->getBottomLayerNum()) {
              getTrackLocs(false, currLayerNum - 2, yl(pinRect), yh(pinRect), yLocs);
            } else {
              getTrackLocs(false, currLayerNum, yl(pinRect), yh(pinRect), yLocs);
            }
          }
          // gen new temp on-track access point if any
          frCoord xLoc, yLoc;
          // xLoc
          if (!xLocs.empty() && !isInitDR()) {
            xLoc = *(xLocs.begin());
          } else {
            xLoc = (xl(pinRect) + xh(pinRect)) / 2;
          }
          // xLoc
          if (!yLocs.empty() && !isInitDR()) {
            yLoc = *(yLocs.begin());
          } else {
            yLoc = (yl(pinRect) + yh(pinRect)) / 2;
          }
          if (!isInitDR() || (xLoc != xh(routeRect) || yLoc != yh(routeRect))) {
            // TODO: update as drAccessPattern updated
            auto uap = std::make_unique<drAccessPattern>();
            frPoint pt(xLoc, yLoc);
            uap->setBeginLayerNum(currLayerNum);
            uap->setPoint(pt);
            // prevent unchecked planar access
            vector<bool> validAccess(6, true);
            validAccess[5] = false;
            if (currLayerNum == VIA_ACCESS_LAYERNUM) {
              validAccess[0] = false;
              validAccess[1] = false;
              validAccess[2] = false;
              validAccess[3] = false;
            }
            uap->setValidAccess(validAccess);
            uap->setOnTrack(false, true);
            uap->setOnTrack(false, false);
            uap->setPin(dPin);
            // any non-zero value works
            uap->setPinCost(7);
            // to resolve temp AP end seg minArea patch problem
            // frCoord reqArea = 0;
            auto minAreaConstraint = getDesign()->getTech()->getLayer(currLayerNum)->getAreaConstraint();
            if (minAreaConstraint) {
              auto reqArea = minAreaConstraint->getMinArea();
              uap->setBeginArea(reqArea);
            }

            dPin->addAccessPattern(uap);
            break;
          }
        } else {
          cout << "Error: initNet_termGenAp_new unsupported pinFig\n";
        }
      }
    }
  } else if (dPinTerm->typeId() == frcTerm) {
    auto term = static_cast<frTerm*>(dPinTerm);
    for (auto &uPin: term->getPins()) {
      auto pin = uPin.get();
      bool hasTempAp = false;
      for (auto &uPinFig: pin->getFigs()) {
        auto pinFig = uPinFig.get();
        // horizontal tracks == yLocs
        std::set<frCoord> xLocs, yLocs;
        if (pinFig->typeId() == frcRect) {
          auto rpinRect = static_cast<frRect*>(pinFig);
          frLayerNum currLayerNum = rpinRect->getLayerNum();
          if (getTech()->getLayer(currLayerNum)->getType() != frLayerTypeEnum::ROUTING) {
            continue;
          }
          frRect instPinRect(*rpinRect);
          // instPinRect.move(xform);
          frBox instPinRectBBox;
          instPinRect.getBBox(instPinRectBBox);
          Rectangle pinRect(instPinRectBBox.left(), instPinRectBBox.bottom(), instPinRectBBox.right(), instPinRectBBox.top());
          if (!boost::polygon::intersect(pinRect, routeRect)) {
            continue;
          }
          // pinRect now equals intersection of pinRect and routeRect
          auto currPrefRouteDir = getTech()->getLayer(currLayerNum)->getDir();
          bool useCenterLine = true;
          auto xSpan = instPinRectBBox.right() - instPinRectBBox.left();
          auto ySpan = instPinRectBBox.top() - instPinRectBBox.bottom();
          bool isPinRectHorz = (xSpan > ySpan);
          // if ((isPinRectHorz && currPrefRouteDir == frcHorzPrefRoutingDir) ||
          //     (!isPinRectHorz && currPrefRouteDir == frcVertPrefRoutingDir)) {
          //   auto layerWidth = getTech()->getLayer(currLayerNum)->getWidth();
          //   if ((isPinRectHorz && instPinRectBBox.width() < 2 * layerWidth) ||
          //       (!isPinRectHorz && instPinRectBBox.width() < 2 * layerWidth)) {
          //     useCenterLine = true;
          //   }

          // }

          if (!useCenterLine) {
            // get intersecting tracks if any
            if (currPrefRouteDir == frcHorzPrefRoutingDir) {
              getTrackLocs(true, currLayerNum, yl(pinRect), yh(pinRect), yLocs);
              if (currLayerNum + 2 <= getDesign()->getTech()->getTopLayerNum()) {
                getTrackLocs(false, currLayerNum + 2, xl(pinRect), xh(pinRect), xLocs);
              } else if (currLayerNum - 2 >= getDesign()->getTech()->getBottomLayerNum()) {
                getTrackLocs(false, currLayerNum - 2, xl(pinRect), xh(pinRect), xLocs);
              } else {
                getTrackLocs(false, currLayerNum, xl(pinRect), xh(pinRect), xLocs);
              }
            } else {
              getTrackLocs(false, currLayerNum, xl(pinRect), xh(pinRect), xLocs);
              if (currLayerNum + 2 <= getDesign()->getTech()->getTopLayerNum()) {
                getTrackLocs(false, currLayerNum + 2, yl(pinRect), yh(pinRect), yLocs);
              } else if (currLayerNum - 2 >= getDesign()->getTech()->getBottomLayerNum()) {
                getTrackLocs(false, currLayerNum - 2, yl(pinRect), yh(pinRect), yLocs);
              } else {
                getTrackLocs(false, currLayerNum, yl(pinRect), yh(pinRect), yLocs);
              }
            }
          } else {
            int layerWidth = getTech()->getLayer(currLayerNum)->getWidth(); // for ISPD off track pins
            if (isPinRectHorz) {
              bool didUseCenterline = false;
              frCoord manuGrid = getDesign()->getTech()->getManufacturingGrid();
              auto centerY = (instPinRectBBox.top() + instPinRectBBox.bottom()) / 2 / manuGrid * manuGrid;
              if (centerY >= yl(routeRect) && centerY < yh(routeRect)) {
                yLocs.insert(centerY);
                didUseCenterline = true;
              }
              if (!didUseCenterline) {
                getTrackLocs(true, currLayerNum, yl(pinRect), yh(pinRect), yLocs);
              }
              if (didUseCenterline) {
                if (currLayerNum + 2 <= getDesign()->getTech()->getTopLayerNum()) {
                  getTrackLocs(false, currLayerNum + 2, xl(pinRect), xh(pinRect), xLocs);
                } else if (currLayerNum - 2 >= getDesign()->getTech()->getBottomLayerNum()) {
                  getTrackLocs(false, currLayerNum - 2, xl(pinRect), xh(pinRect), xLocs);
                } else {
                  getTrackLocs(false, currLayerNum, xl(pinRect), xh(pinRect), xLocs);
                }
              } else {
                frCoord lowerBoundX = xl(pinRect);
                frCoord upperBoundX = xh(pinRect);
                if ((upperBoundX - lowerBoundX) >= 2 * layerWidth) {
                  lowerBoundX += layerWidth;
                  upperBoundX -= layerWidth;
                }
                if (currLayerNum + 2 <= getDesign()->getTech()->getTopLayerNum()) {
                  getTrackLocs(false, currLayerNum + 2, lowerBoundX, upperBoundX, xLocs);
                } else if (currLayerNum - 2 >= getDesign()->getTech()->getBottomLayerNum()) {
                  getTrackLocs(false, currLayerNum - 2, lowerBoundX, upperBoundX, xLocs);
                } else {
                  getTrackLocs(false, currLayerNum, lowerBoundX, upperBoundX, xLocs);
                }
              }

            } else {
              bool didUseCenterline = false;
              frCoord manuGrid = getDesign()->getTech()->getManufacturingGrid();
              auto centerX = (instPinRectBBox.left() + instPinRectBBox.right()) / 2 / manuGrid * manuGrid;
              if (centerX >= xl(routeRect) && centerX < xh(routeRect)) {
                xLocs.insert(centerX);
                didUseCenterline = true;
              }
              if (!didUseCenterline) {
                getTrackLocs(false, currLayerNum, xl(pinRect), xh(pinRect), xLocs);
              }
              if (didUseCenterline) {
                if (currLayerNum + 2 <= getDesign()->getTech()->getTopLayerNum()) {
                  getTrackLocs(false, currLayerNum + 2, yl(pinRect), yh(pinRect), yLocs);
                } else if (currLayerNum - 2 >= getDesign()->getTech()->getBottomLayerNum()) {
                  getTrackLocs(false, currLayerNum - 2, yl(pinRect), yh(pinRect), yLocs);
                } else {
                  getTrackLocs(false, currLayerNum, yl(pinRect), yh(pinRect), yLocs);
                }
              } else {
                frCoord lowerBoundY = yl(pinRect);
                frCoord upperBoundY = yh(pinRect);
                if ((upperBoundY - lowerBoundY) >= 2 * layerWidth) {
                  lowerBoundY += layerWidth;
                  upperBoundY -= layerWidth;
                  if (currLayerNum + 2 <= getDesign()->getTech()->getTopLayerNum()) {
                    getTrackLocs(false, currLayerNum + 2, lowerBoundY, upperBoundY, yLocs);
                  } else if (currLayerNum - 2 >= getDesign()->getTech()->getBottomLayerNum()) {
                    getTrackLocs(false, currLayerNum - 2, lowerBoundY, upperBoundY, yLocs);
                  } else {
                    getTrackLocs(false, currLayerNum, lowerBoundY, upperBoundY, yLocs);
                  }
                }
              }

            }
          }

          // gen new temp on-track access point if any
          if (!xLocs.empty() && !yLocs.empty()) {
            // TODO: update access pattern information as needed
            for (auto xLoc: xLocs) {
              for (auto yLoc: yLocs) {
                auto uap = std::make_unique<drAccessPattern>();
                // auto xLoc =*(xLocs.begin());
                // auto yLoc =*(yLocs.begin());
                frPoint pt(xLoc, yLoc);
                uap->setBeginLayerNum(currLayerNum);
                uap->setPoint(pt);
                // to resolve temp AP end seg minArea patch problem
                // frCoord reqArea = 0;
                auto minAreaConstraint = getDesign()->getTech()->getLayer(currLayerNum)->getAreaConstraint();
                if (minAreaConstraint) {
                  auto reqArea = minAreaConstraint->getMinArea();
                  uap->setBeginArea(reqArea);
                }
                // io pin pref direction setting
                // Point pinCenter;
                // center(pinCenter, pinRect);
                vector<bool> validAccess(6, false);
                if (isPinRectHorz) {
                    validAccess[0] = true;
                    validAccess[2] = true;
                } else {
                    validAccess[3] = true;
                    validAccess[1] = true;
                }
                uap->setValidAccess(validAccess);
                uap->setPin(dPin);
                if (!isInitDR() || xLoc != xh(routeRect) || yLoc != yh(routeRect)) {
                  if (xLoc >= xl(routeRect) && xLoc < xh(routeRect) && yLoc >= yl(routeRect) && yLoc < yh(routeRect)) {
                    hasTempAp = true;
                    dPin->addAccessPattern(uap);
                    // if (term->getName() == string("pin128")) {
                    //   cout << "@@@ debug @@@: pin128 temp AP loc (" << xLoc / 2000.0 << ", " << yLoc / 2000.0 << ")\n";
                    // }
                    // break;
                  }
                }
              }
            }

            if (hasTempAp) {
              break;
            }

          }
        } else {
          cout << "Error: initNet_termGenAp_new unsupported pinFig\n";
        }
      }

      // no on-track temp ap found
      if (!hasTempAp) {
        for (auto &uPinFig: pin->getFigs()) {
          auto pinFig = uPinFig.get();
          // horizontal tracks == yLocs
          std::set<frCoord> xLocs, yLocs;
          if (pinFig->typeId() == frcRect) {
            auto rpinRect = static_cast<frRect*>(pinFig);
            frLayerNum currLayerNum = rpinRect->getLayerNum();
            if (getTech()->getLayer(currLayerNum)->getType() != frLayerTypeEnum::ROUTING) {
              continue;
            }
            frRect instPinRect(*rpinRect);
            // instPinRect.move(xform);
            frBox instPinRectBBox;
            instPinRect.getBBox(instPinRectBBox);
            Rectangle pinRect(instPinRectBBox.left(), instPinRectBBox.bottom(), instPinRectBBox.right(), instPinRectBBox.top());
            if (!boost::polygon::intersect(pinRect, routeRect)) {
              continue;
            }
            // pinRect now equals intersection of pinRect and routeRect

            // auto currPrefRouteDir = getTech()->getLayer(currLayerNum)->getDir();
            // // get intersecting tracks if any
            // if (currPrefRouteDir == frcHorzPrefRoutingDir) {
            //   getTrackLocs(true, currLayerNum, yl(pinRect), yh(pinRect), yLocs);
            //   if (currLayerNum + 2 <= getDesign()->getTech()->getTopLayerNum()) {
            //     getTrackLocs(false, currLayerNum + 2, xl(pinRect), xh(pinRect), xLocs);
            //   } else if (currLayerNum - 2 >= getDesign()->getTech()->getBottomLayerNum()) {
            //     getTrackLocs(false, currLayerNum - 2, xl(pinRect), xh(pinRect), xLocs);
            //   } else {
            //     getTrackLocs(false, currLayerNum, xl(pinRect), xh(pinRect), xLocs);
            //   }
            // } else {
            //   getTrackLocs(false, currLayerNum, xl(pinRect), xh(pinRect), xLocs);
            //   if (currLayerNum + 2 <= getDesign()->getTech()->getTopLayerNum()) {
            //     getTrackLocs(false, currLayerNum + 2, yl(pinRect), yh(pinRect), yLocs);
            //   } else if (currLayerNum - 2 >= getDesign()->getTech()->getBottomLayerNum()) {
            //     getTrackLocs(false, currLayerNum - 2, yl(pinRect), yh(pinRect), yLocs);
            //   } else {
            //     getTrackLocs(false, currLayerNum, yl(pinRect), yh(pinRect), yLocs);
            //   }
            // }
            // // gen new temp on-track access point if any
            // frCoord xLoc, yLoc;
            // // xLoc
            // if (!xLocs.empty()) {
            //   xLoc = *(xLocs.begin());
            // } else {
            //   xLoc = (xl(pinRect) + xh(pinRect)) / 2;
            // }

            frCoord xLoc, yLoc;
            auto instPinCenterX = (instPinRectBBox.left() + instPinRectBBox.right()) / 2;
            auto instPinCenterY = (instPinRectBBox.bottom() + instPinRectBBox.top()) / 2;
            auto pinCenterX = (xl(pinRect) + xh(pinRect)) / 2;
            auto pinCenterY = (yl(pinRect) + yh(pinRect)) / 2;
            if (instPinCenterX >= xl(routeRect) && instPinCenterX < xh(routeRect)) {
              xLoc = instPinCenterX;
            } else {
              xLoc = pinCenterX;
            }
            if (instPinCenterY >= yl(routeRect) && instPinCenterY < yh(routeRect)) {
              yLoc = instPinCenterY;
            } else {
              yLoc = pinCenterY;
            }

            if (!isInitDR() || xLoc != xh(routeRect) || yLoc != yh(routeRect)) {
              // TODO: update as drAccessPattern updated
              auto uap = std::make_unique<drAccessPattern>();
              frPoint pt(xLoc, yLoc);
              uap->setBeginLayerNum(currLayerNum);
              uap->setPoint(pt);
              uap->setPin(dPin);
              // to resolve temp AP end seg minArea patch problem
              // frCoord reqArea = 0;
              auto minAreaConstraint = getDesign()->getTech()->getLayer(currLayerNum)->getAreaConstraint();
              if (minAreaConstraint) {
                auto reqArea = minAreaConstraint->getMinArea();
                uap->setBeginArea(reqArea);
              }
              // if (dPinTerm->typeId() == frcTerm) {
              //   // io pin pref direction setting
              //   Point pinCenter;
              //   center(pinCenter, pinRect);
              //   vector<bool> validAccess(6, true);
              //   validAccess[4] = false;
              //   validAccess[5] = false;
              //   if (getDesign()->getTech()->getLayer(currLayerNum)->getDir() == frPrefRoutingDirEnum::frcHorzPrefRoutingDir) {
              //     validAccess[1] = false;
              //     validAccess[3] = false;
              //   } else {
              //     validAccess[0] = false;
              //     validAccess[2] = false;
              //   }
              //   uap->setValidAccess(validAccess);
              // }

              dPin->addAccessPattern(uap);
              break;
            }
          } else {
            cout << "Error: initNet_termGenAp_new unsupported pinFig\n";
          }
        }
      }
    }
  } else {
    cout << "Error: initNet_termGenAp_new unexpected type\n";
  }
}

// when isHorzTracks == true, it means track loc == y loc
void FlexDRWorker::getTrackLocs(bool isHorzTracks, frLayerNum currLayerNum, frCoord low, frCoord high, std::set<frCoord> &trackLocs) {
  frPrefRoutingDirEnum currPrefRouteDir = getTech()->getLayer(currLayerNum)->getDir();
  for (auto &tp: design->getTopBlock()->getTrackPatterns(currLayerNum)) {
    if (tp->isHorizontal() && currPrefRouteDir == frcVertPrefRoutingDir ||
       !tp->isHorizontal() && currPrefRouteDir == frcHorzPrefRoutingDir) {
      int trackNum = (low - tp->getStartCoord()) / (int)tp->getTrackSpacing();
      if (trackNum < 0) {
        trackNum = 0;
      }
      if (trackNum * (int)tp->getTrackSpacing() + tp->getStartCoord() < low) {
        ++trackNum;
      }
      for (;
           trackNum < (int)tp->getNumTracks() &&
           trackNum * (int)tp->getTrackSpacing() + tp->getStartCoord() <= high;
           ++trackNum) {
        frCoord trackLoc = trackNum * tp->getTrackSpacing() + tp->getStartCoord();
        trackLocs.insert(trackLoc);
        if (tp->isHorizontal() && !isHorzTracks) {
          trackLocs.insert(trackLoc);
        } else if (!tp->isHorizontal() && isHorzTracks) {
          trackLocs.insert(trackLoc);
        } else {
          continue;
        }
      }
    }
  }
}

void FlexDRWorker::initNet_term_new(drNet* dNet, vector<frBlockObject*> &terms) {
  bool enableOutput = false;
  //bool enableOutput = true;
  for (auto term: terms) {
    auto dPin = make_unique<drPin>();
    dPin->setFrTerm(term);
    // ap
    frTransform instXform; // (0,0), frcR0
    frTransform shiftXform;
    frTerm* trueTerm = nullptr;
    string  name;
    //bool hasInst = false;
    frInst* inst = nullptr;
    //vector<frAccessPoint*> *instTermPrefAps = nullptr;
    if (term->typeId() == frcInstTerm) {
      //hasInst = true;
      inst = static_cast<frInstTerm*>(term)->getInst();
      //inst->getTransform(instXform);
      inst->getTransform(shiftXform);
      shiftXform.set(frOrient(frcR0));
      inst->getUpdatedXform(instXform);
      //inst->getUpdatedXform(shiftXform, true); // get no orient version
      trueTerm = static_cast<frInstTerm*>(term)->getTerm();
      name = inst->getName() + string("/") + trueTerm->getName();
      //instTermPrefAps = static_cast<frInstTerm*>(term)->getAccessPoints();
    } else if (term->typeId() == frcTerm) {
      trueTerm = static_cast<frTerm*>(term);
      name = string("PIN/") + trueTerm->getName();
    }
    if (enableOutput) {
      cout <<"pin " <<name;
    }
    int pinIdx = 0;
    int pinAccessIdx = (inst) ? inst->getPinAccessIdx() : -1;
    for (auto &pin: trueTerm->getPins()) {
      frAccessPoint* prefAp = nullptr;
      if (inst) {
        prefAp = (static_cast<frInstTerm*>(term)->getAccessPoints())[pinIdx];
      }
      if (!pin->hasPinAccess()) {
        continue;
      }
      if (pinAccessIdx == -1) {
        continue;
      }
      for (auto &ap: pin->getPinAccess(pinAccessIdx)->getAccessPoints()) {
        frPoint bp;
        ap->getPoint(bp);
        if (enableOutput) {
          cout <<" (" <<bp.x() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<", "
                      <<bp.y() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<") origin";
        }
        auto bNum = ap->getLayerNum();
        auto bLayer = getDesign()->getTech()->getLayer(bNum);
        bp.transform(shiftXform);

        auto dAp  = make_unique<drAccessPattern>();
        dAp->setPoint(bp);
        // if (term->typeId() == frcInstTerm) {
        //   inst = static_cast<frInstTerm*>(term)->getInst();
        //   trueTerm = static_cast<frInstTerm*>(term)->getTerm();
        //   if (inst->getRefBlock()->getName() == string("DFFSQ_X1N_A10P5PP84TR_C14_mod") && trueTerm->getName() == string("Q")) {
        //     cout << "@@@191028: (" << bp.x() / 2000.0 << ", " << bp.y() / 2000.0 << "), routeBox = ("
        //          << getRouteBox().left() / 2000.0 << ", " << getRouteBox().bottom() / 2000.0 << ") - ("
        //          << getRouteBox().right() / 2000.0 << ", " << getRouteBox().top() / 2000.0 << ")\n";
        //   }
        // }
        dAp->setBeginLayerNum(bNum);
        if (ap.get() == prefAp) {
          dAp->setPinCost(0);
        } else {
          dAp->setPinCost(1);
        }
        // set min area
        if (ENABLE_BOUNDARY_MAR_FIX) {
          auto minAreaConstraint = getDesign()->getTech()->getLayer(bNum)->getAreaConstraint();
          if (minAreaConstraint) {
            auto reqArea = minAreaConstraint->getMinArea();
            dAp->setBeginArea(reqArea);
          }
        }
        dAp->setValidAccess(ap->getAccess());
        if (ap->hasAccess(frDirEnum::U)) {
          if (!(ap->getViaDefs().empty())) {
            dAp->setAccessViaDef(frDirEnum::U, &(ap->getViaDefs()));
          }
        }
        //if (!(ap->getAccessViaDef(frDirEnum::D).empty())) {
        //  dAp->setAccessViaDef(frDirEnum::D, &(ap->getAccessViaDef(frDirEnum::D)));
        //}
        if (getRouteBox().contains(bp)) {
          if (isInitDR() && getRouteBox().right() == bp.x() && getRouteBox().top() == bp.y()) {
            if (enableOutput) {
              cout <<" (" <<bp.x() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<", "
                          <<bp.y() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<") skipped";
            }
          } else if ((getRouteBox().right() == bp.x() && bLayer->getDir() == frcVertPrefRoutingDir && bLayer->getLef58RectOnlyConstraint()) ||
                     (getRouteBox().top() == bp.y() && bLayer->getDir() == frcHorzPrefRoutingDir && bLayer->getLef58RectOnlyConstraint())) {
            if (enableOutput) {
              cout <<" (" <<bp.x() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<", "
                          <<bp.y() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<") skipped";
            }
          } else {
            dPin->addAccessPattern(dAp);
            if (enableOutput) {
              cout <<" (" <<bp.x() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<", "
                          <<bp.y() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<") added";
            }
          }
        } else {
          if (enableOutput) {
            cout <<" (" <<bp.x() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<", "
                        <<bp.y() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<") skipped";
          }
        }
      }
      pinIdx++;
    }

    if (enableOutput) {
       cout <<endl;
       cout <<"ap size = " <<dPin->getAccessPatterns().size() <<endl;
    }

    if (dPin->getAccessPatterns().empty()) {
      if (enableOutput) {
        cout <<"Warning: pin " <<name <<" does not have pre-calculated ap, gen temp ap ";
        //for (auto &[bp, bNum]: pts) {
        //  cout <<" (" <<bp.x() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<", "
        //              <<bp.y() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<") ";
        //}
        //cout <<endl;
      }
      initNet_termGenAp_new(dPin.get());
      if (dPin->getAccessPatterns().empty()) {
        cout <<endl <<"Error: pin " <<name <<" still does not have temp ap" <<endl;
        exit(1);
      } else {
        if (enableOutput) {
          for (auto &ap: dPin->getAccessPatterns()) {
            frPoint bp;
            ap->getPoint(bp);
            cout <<" temp ap (" <<bp.x() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<", "
                        <<bp.y() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<") ";
          }
          cout <<endl;
        }
        // if (dNet->getFrNet()->getName() == string("iopin242")) {
        //   cout <<"@@@@@debug ";
        //   if (term->typeId() == frcInstTerm) {
        //     auto inst = static_cast<frInstTerm*>(term)->getInst();
        //     auto trueTerm = static_cast<frInstTerm*>(term)->getTerm();
        //     name = inst->getName() + string("/") + trueTerm->getName();
        //   } else if (term->typeId() == frcTerm) {
        //     trueTerm = static_cast<frTerm*>(term);
        //     name = string("PIN/") + trueTerm->getName();
        //   }
        //   for (auto &ap: dPin->getAccessPatterns()) {
        //     frPoint bp;
        //     ap->getPoint(bp);
        //       cout <<" (" <<bp.x() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<", "
        //                   <<bp.y() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<") ";
        //   }
        //   cout <<endl;
        // }
      }
    }
    dPin->setId(pinCnt);
    pinCnt++;
    dNet->addPin(dPin);
  }
}

void FlexDRWorker::initNet_boundary(drNet* dNet,
                                    vector<unique_ptr<drConnFig> > &extObjs) {
  //bool enableOutput = true;
  bool enableOutput = false;
  //if (!isInitDR() && dNet->getFrNet()->getName() == string("net14488")) {
  //if (!isInitDR() && dNet->getFrNet()->getName() == string("net100629")) {
  //  enableOutput = true;
  //  cout <<"here" <<endl;
  //}
  auto gridBBox = getRouteBox();
  // location to area
  map<pair<frPoint, frLayerNum>, frCoord> extBounds;
  frSegStyle segStyle;
  frCoord currArea = 0;
  if (!isInitDR()) {
    for (auto &obj: extObjs) {
      if (obj->typeId() == drcPathSeg) {
        auto ps = static_cast<drPathSeg*>(obj.get());
        frPoint begin, end;
        ps->getPoints(begin, end);
        // set begin area
        // moved to initNets_boundaryArea
        //if (ENABLE_BOUNDARY_MAR_FIX) {
        //  ps->getStyle(segStyle);
        //  currArea = segStyle.getWidth() * (end.x() - begin.x() + end.y() - begin.y());
        //}
        frLayerNum lNum = ps->getLayerNum();
        // vert pathseg
        if (begin.x() == end.x() && begin.x() >= gridBBox.left() && end.x() <= gridBBox.right()) {
          if (begin.y() == gridBBox.top()) {
            if (enableOutput) {
              cout << "top bound ("
                   << begin.x() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() << ", "
                   << begin.y() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() << ") - ("
                   << end.x()   * 1.0 / getDesign()->getTopBlock()->getDBUPerUU()<< ", "
                   << end.y()   * 1.0 / getDesign()->getTopBlock()->getDBUPerUU()<< ") "
                   << getTech()->getLayer(lNum)->getName() <<"\n";
            }
            //extBounds.insert(make_pair(begin, lNum));
            extBounds[make_pair(begin, lNum)] = currArea;
          }
          if (end.y() == gridBBox.bottom()) {
            if (enableOutput) {
              cout << "bottom bound ("
                   << begin.x() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() << ", "
                   << begin.y() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() << ") - ("
                   << end.x()   * 1.0 / getDesign()->getTopBlock()->getDBUPerUU()<< ", "
                   << end.y()   * 1.0 / getDesign()->getTopBlock()->getDBUPerUU()<< ") "
                   << getTech()->getLayer(lNum)->getName() <<"\n";
            }
            //extBounds.insert(make_pair(end, lNum));
            extBounds[make_pair(end, lNum)] = currArea;
          }
        // horz pathseg
        } else if (begin.y() == end.y() && begin.y() >= gridBBox.bottom() && end.y() <= gridBBox.top()) {
          if (begin.x() == gridBBox.right()) {
            if (enableOutput) {
              cout << "right bound ("
                   << begin.x() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() << ", "
                   << begin.y() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() << ") - ("
                   << end.x()   * 1.0 / getDesign()->getTopBlock()->getDBUPerUU()<< ", "
                   << end.y()   * 1.0 / getDesign()->getTopBlock()->getDBUPerUU()<< ") "
                   << getTech()->getLayer(lNum)->getName() <<"\n";
            }
            //extBounds.insert(make_pair(begin, lNum));
            extBounds[make_pair(begin, lNum)] = currArea;
          }
          if (end.x() == gridBBox.left()) {
            if (enableOutput) {
              cout << "left bound ("
                   << begin.x() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() << ", "
                   << begin.y() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() << ") - ("
                   << end.x()   * 1.0 / getDesign()->getTopBlock()->getDBUPerUU()<< ", "
                   << end.y()   * 1.0 / getDesign()->getTopBlock()->getDBUPerUU()<< ") "
                   << getTech()->getLayer(lNum)->getName() <<"\n";
            }
            //extBounds.insert(make_pair(end, lNum));
            extBounds[make_pair(end, lNum)] = currArea;
          }
        }
      }
    }
  // initDR
  } else {
    auto it = boundaryPin.find(dNet->getFrNet());
    //cout <<string(dNet->getFrNet() == nullptr ? "null" : dNet->getFrNet()->getName()) <<endl;
    if (it != boundaryPin.end()) {
      //cout <<"here" <<endl;
      //extBounds = it->second;
      transform(it->second.begin(), it->second.end(), inserter(extBounds, extBounds.end()),
                [](const pair<frPoint, frLayerNum> &pr) {
                  return make_pair(pr, 0);
                });
      if (enableOutput) {
        for (auto &[pt, lNum]: it->second) {
          cout << "init bound ("
               << pt.x() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() << ", "
               << pt.y() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() << ") "
               << getTech()->getLayer(lNum)->getName() <<"\n";
        }
      }
    }
  }
  //for (auto &[pt, lNum]: extBounds) {
  for (auto &[pr, area]: extBounds) {
    auto &[pt, lNum] = pr;
    auto dPin = make_unique<drPin>();
    auto dAp  = make_unique<drAccessPattern>();
    dAp->setPoint(pt);
    dAp->setBeginLayerNum(lNum);
    // set begin area
    //if (ENABLE_BOUNDARY_MAR_FIX) {
    //  dAp->setBeginArea(area);
    //}
    dPin->addAccessPattern(dAp);
    // ap
    dPin->setId(pinCnt);
    pinCnt++;
    dNet->addPin(dPin);
  }
}
