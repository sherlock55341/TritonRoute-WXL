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

void FlexDRWorker::initMazeCost_guide_helper(drNet* net, bool isAdd) {
  //bool enableOutput = true;
  bool enableOutput = false;
  FlexMazeIdx mIdx1, mIdx2;
  frBox box, tmpBox;
  frLayerNum lNum;
  frMIdx z;
  for (auto &rect: net->getOrigGuides()) {
    rect.getBBox(tmpBox);
    //tmpBox.bloat(1000, box);
    tmpBox.bloat(0, box);
    lNum = rect.getLayerNum();
    z = gridGraph.getMazeZIdx(lNum);
    gridGraph.getIdxBox(mIdx1, mIdx2, box);
    if (isAdd) {
      gridGraph.setGuide(mIdx1.x(), mIdx1.y(), mIdx2.x(), mIdx2.y(), z);
      if (enableOutput) {
        double dbu = getDesign()->getTopBlock()->getDBUPerUU();
        cout <<"add guide for " <<net->getFrNet()->getName() <<": ("
             <<box.left()  / dbu <<", " <<box.bottom() / dbu<<") ("
             <<box.right() / dbu <<", " <<box.top()    / dbu <<") ("
             <<mIdx1.x() <<", " <<mIdx1.y() <<", " <<z <<") ("
             <<mIdx2.x() <<", " <<mIdx2.y() <<", " <<z <<") "
             <<getDesign()->getTech()->getLayer(lNum)->getName()
             <<endl <<flush;
      }
    } else {
      gridGraph.resetGuide(mIdx1.x(), mIdx1.y(), mIdx2.x(), mIdx2.y(), z);
      if (enableOutput) {
        double dbu = getDesign()->getTopBlock()->getDBUPerUU();
        cout <<"sub guide for " <<net->getFrNet()->getName() <<": ("
             <<box.left()  / dbu <<", " <<box.bottom() / dbu <<") ("
             <<box.right() / dbu <<", " <<box.top()    / dbu <<") ("
             <<mIdx1.x() <<", " <<mIdx1.y() <<", " <<z <<") ("
             <<mIdx2.x() <<", " <<mIdx2.y() <<", " <<z <<") "
             <<getDesign()->getTech()->getLayer(lNum)->getName()
             <<endl <<flush;
      }
    }
  }
}

void FlexDRWorker::initMazeCost() {
  // init Maze cost by snet shapes and blockages
  initMazeCost_fixedObj();
  // init Maze Cost by pin shapes and snet shapes and blockages
  // initMazeCost_pin();
  // added in maze route
  // via access cost
  //initMazeCost_via();
  initMazeCost_ap();
  // init Maze Cost by connFig
  initMazeCost_connFig();
  // init Maze Cost by planar access terms (prevent early wrongway / turn)
  initMazeCost_planarTerm();
}

void FlexDRWorker::initMazeCost_pin_helper(const frBox &box, frCoord bloatDist, frMIdx zIdx, bool isAddPathCost) {
  FlexMazeIdx mIdx1, mIdx2;
  frBox bloatBox;
  box.bloat(bloatDist, bloatBox);
  gridGraph.getIdxBox(mIdx1, mIdx2, bloatBox);
  for (int i = mIdx1.x(); i <= mIdx2.x(); i++) {
    for (int j = mIdx1.y(); j <= mIdx2.y(); j++) {
      // gridGraph.setShapePlanar(i, j, zIdx);
      // gridGraph.setShapeVia(i, j, zIdx);
      if (isAddPathCost) {
        gridGraph.addShapeCostPlanar(i, j, zIdx);
        gridGraph.addShapeCostVia(i, j, zIdx);
      } else {
        gridGraph.subShapeCostPlanar(i, j, zIdx);
        gridGraph.subShapeCostVia(i, j, zIdx);
      }
    }
  }
}

// void FlexDRWorker::initMazeCost_pin(drNet *net, bool isAddPathCost) {
//   if (!net->getFrNet()) {
//     return;
//   }
//   auto pins = getNetPins(net->getFrNet());
//   if (!pins) {
//     return;
//   }

//   for (auto pin: *pins) {
//     auto obj = pin.first;
//     auto zIdx = pin.second.first;
//     auto box = pin.second.second;
//     if (obj->typeId() == frcTerm) {
//       // bloat dist is pre calculated and adjusted to box
//       initMazeCost_pin_helper(box, 0, zIdx, isAddPathCost);
//     } else if (obj->typeId() == frcInstTerm) {

//     }
//   }
// }

// void FlexDRWorker::initMazeCost_pin_getFrTerms() {
//   vector<rq_rptr_value_t<frBlockObject> > result;
//   frBox box;
//   //frCoord width = 0;
//   frCoord bloatDist = 0;
//   frMIdx  zIdx = 0;
//   map<frNet*, set<frBlockObject*> > frNet2Terms;
//   for (auto layerNum = getTech()->getBottomLayerNum(); layerNum <= getTech()->getTopLayerNum(); ++layerNum) {
//     bool isRoutingLayer = true;
//     result.clear();
//     if (getTech()->getLayer(layerNum)->getType() == frLayerTypeEnum::ROUTING) {
//       isRoutingLayer = true;
//       zIdx = gridGraph.getMazeZIdx(layerNum);
//     } else if (getTech()->getLayer(layerNum)->getType() == frLayerTypeEnum::CUT) {
//       isRoutingLayer = false;
//       if (getTech()->getBottomLayerNum() <= layerNum - 1 && getTech()->getLayer(layerNum - 1)->getType() == frLayerTypeEnum::ROUTING) {
//         zIdx = gridGraph.getMazeZIdx(layerNum - 1);
//       } else {
//         continue;
//       }
//     } else {
//       continue;
//     }
//     //width = getTech()->getLayer(layerNum)->getWidth();
//     getRegionQuery()->query(getExtBox(), layerNum, result);
//     for (auto &[boostb, obj]: result) {
//       if (obj->typeId() == frcTerm) {
//         frNet2Terms[static_cast<frTerm*>(obj)->getNet()].insert(obj);
//       } else if (obj->typeId() == frcInstTerm) {
//         frNet2Terms[static_cast<frInstTerm*>(obj)->getNet()].insert(obj);
//       // snet
//       } else if (obj->typeId() == frcPathSeg) {
//         ;
//       // snet
//       } else if (obj->typeId() == frcVia) {
//         ;
//       } else if (obj->typeId() == frcBlockage) {
//         ;
//       } else if (obj->typeId() == frcInstBlockage) {
//         ;
//       } else {
//         cout <<"Warning: unsupported type in initMazeCost_pin" <<endl;
//       }
//     }
//   }

// }

// init maze cost for snet objs and blockages
void FlexDRWorker::initMazeCost_fixedObj() {
  vector<rq_rptr_value_t<frBlockObject> > result;
  frBox box;
  //frCoord width = 0;
  // frCoord bloatDist = 0;
  frMIdx zIdx = 0;
  map<frNet*, set<frBlockObject*> > frNet2Terms;
  for (auto layerNum = getTech()->getBottomLayerNum(); layerNum <= getTech()->getTopLayerNum(); ++layerNum) {
    bool isRoutingLayer = true;
    result.clear();
    if (getTech()->getLayer(layerNum)->getType() == frLayerTypeEnum::ROUTING) {
      isRoutingLayer = true;
      zIdx = gridGraph.getMazeZIdx(layerNum);
    } else if (getTech()->getLayer(layerNum)->getType() == frLayerTypeEnum::CUT) {
      isRoutingLayer = false;
      if (getTech()->getBottomLayerNum() <= layerNum - 1 && getTech()->getLayer(layerNum - 1)->getType() == frLayerTypeEnum::ROUTING) {
        zIdx = gridGraph.getMazeZIdx(layerNum - 1);
      } else {
        continue;
      }
    } else {
      continue;
    }
    //width = getTech()->getLayer(layerNum)->getWidth();
    getRegionQuery()->query(getExtBox(), layerNum, result);
    // process blockage first, then unblock based on pin shape
    for (auto &[boostb, obj]: result) {
      // term no bloat
      // if (obj->typeId() == frcTerm) {
      //   frNet2Terms[static_cast<frTerm*>(obj)->getNet()].insert(obj);
      // } else if (obj->typeId() == frcInstTerm) {
      //   frNet2Terms[static_cast<frInstTerm*>(obj)->getNet()].insert(obj);
      //   box.set(boostb.min_corner().x(), boostb.min_corner().y(), boostb.max_corner().x(), boostb.max_corner().y());
      //   if (isRoutingLayer) {
      //     // block via edge, if indeed legal via access, later code will unblock
      //     modBlockedVia(box, zIdx, true);
      //   } else {
      //     modCutSpacingCost(box, zIdx, 3, true);
      //     modInterLayerCutSpacingCost(box, zIdx, 3, true);
      //     modInterLayerCutSpacingCost(box, zIdx, 3, false);
      //   }
      // // snet
      // } else if (obj->typeId() == frcPathSeg) {
      //   if (QUICKDRCTEST) {
      //     auto ps = static_cast<frPathSeg*>(obj);
      //     cout <<"  initMazeCost_snet " <<ps->getNet()->getName() <<endl;
      //   }
      //   box.set(boostb.min_corner().x(), boostb.min_corner().y(), boostb.max_corner().x(), boostb.max_corner().y());
      //   // assume only routing layer
      //   modMinSpacingCostPlaner(box, zIdx, 3);
      //   modMinSpacingCostVia(box, zIdx, 3, true,  true);
      //   modMinSpacingCostVia(box, zIdx, 3, false, true);
      //   modEolSpacingCost(box, zIdx, 3);
      // // snet
      // } else if (obj->typeId() == frcVia) {
      //   if (QUICKDRCTEST) {
      //     auto via = static_cast<frVia*>(obj);
      //     cout <<"  initMazeCost_snet " <<via->getNet()->getName() <<endl;
      //   }
      //   box.set(boostb.min_corner().x(), boostb.min_corner().y(), boostb.max_corner().x(), boostb.max_corner().y());
      //   if (isRoutingLayer) {
      //     // assume only routing layer
      //     modMinSpacingCostPlaner(box, zIdx, 3);
      //     modMinSpacingCostVia(box, zIdx, 3, true,  false);
      //     modMinSpacingCostVia(box, zIdx, 3, false, false);
      //     modEolSpacingCost(box, zIdx, 3);
      //   } else {
      //     modCutSpacingCost(box, zIdx, 3);
      //     modInterLayerCutSpacingCost(box, zIdx, 3, true);
      //     modInterLayerCutSpacingCost(box, zIdx, 3, false);
      //   }
      // } else
      if (obj->typeId() == frcBlockage) {
        if (QUICKDRCTEST) {
          //auto blk = static_cast<frBlockage*>(obj);
          cout <<"  initMazeCost_blockage block" <<endl;
        }
        box.set(boostb.min_corner().x(), boostb.min_corner().y(), boostb.max_corner().x(), boostb.max_corner().y());
        if (isRoutingLayer) {
          // assume only routing layer
          modMinSpacingCostPlaner(box, zIdx, 3, true);
          modMinSpacingCostVia(box, zIdx, 3, true,  false, true);
          modMinSpacingCostVia(box, zIdx, 3, false, false, true);
          modEolSpacingCost(box, zIdx, 3);
          // block
          modBlockedPlanar(box, zIdx, true);
          modBlockedVia(box, zIdx, true);
        } else {
          modCutSpacingCost(box, zIdx, 3, true);
          modInterLayerCutSpacingCost(box, zIdx, 3, true);
          modInterLayerCutSpacingCost(box, zIdx, 3, false);
        }
      } else if (obj->typeId() == frcInstBlockage) {
        if (QUICKDRCTEST) {
          auto blk = static_cast<frInstBlockage*>(obj);
          cout <<"  initMazeCost_instBlockage " <<blk->getInst()->getName() <<"/OBS" <<endl;
        }
        box.set(boostb.min_corner().x(), boostb.min_corner().y(), boostb.max_corner().x(), boostb.max_corner().y());
        //double dbu = getDesign()->getTopBlock()->getDBUPerUU();
        //cout <<"inst blk here (" <<box.left()  / dbu <<", " <<box.bottom() / dbu <<") ("
        //                         <<box.right() / dbu <<", " <<box.top()    / dbu <<") "
        //     <<getDesign()->getTech()->getLayer(layerNum)->getName() <<endl;

        if (isRoutingLayer) {
          // assume only routing layer
          modMinSpacingCostPlaner(box, zIdx, 3, true);
          modMinSpacingCostVia(box, zIdx, 3, true,  false, true);
          modMinSpacingCostVia(box, zIdx, 3, false, false, true);
          modEolSpacingCost(box, zIdx, 3);
          // block
          modBlockedPlanar(box, zIdx, true);
          modBlockedVia(box, zIdx, true);
        } else {
          modCutSpacingCost(box, zIdx, 3, true);
          modInterLayerCutSpacingCost(box, zIdx, 3, true);
          modInterLayerCutSpacingCost(box, zIdx, 3, false);
        }
      }
      // else {
      //   cout <<"Warning: unsupported type in initMazeCost_fixedObj" <<endl;
      // }
    }
    for (auto &[boostb, obj]: result) {
      // term no bloat
      if (obj->typeId() == frcTerm) {
        frNet2Terms[static_cast<frTerm*>(obj)->getNet()].insert(obj);
      } else if (obj->typeId() == frcInstTerm) {
        frNet2Terms[static_cast<frInstTerm*>(obj)->getNet()].insert(obj);
        box.set(boostb.min_corner().x(), boostb.min_corner().y(), boostb.max_corner().x(), boostb.max_corner().y());
        if (isRoutingLayer) {
          // unblock planar edge for obs over pin, ap will unblock via edge for legal pin access
          modBlockedPlanar(box, zIdx, false);
          if (zIdx <= (VIA_ACCESS_LAYERNUM / 2 - 1)) {
            modMinSpacingCostPlaner(box, zIdx, 3, true);
            modEolSpacingCost(box, zIdx, 3);
          }
        } else {
          modCutSpacingCost(box, zIdx, 3, true);
          modInterLayerCutSpacingCost(box, zIdx, 3, true);
          modInterLayerCutSpacingCost(box, zIdx, 3, false);
        }
      // snet
      } else if (obj->typeId() == frcPathSeg) {
        auto ps = static_cast<frPathSeg*>(obj);
        if (QUICKDRCTEST) {
          cout <<"  initMazeCost_snet " <<ps->getNet()->getName() <<endl;
        }
        box.set(boostb.min_corner().x(), boostb.min_corner().y(), boostb.max_corner().x(), boostb.max_corner().y());
        // assume only routing layer
        modMinSpacingCostPlaner(box, zIdx, 3);
        modMinSpacingCostVia(box, zIdx, 3, true,  true);
        modMinSpacingCostVia(box, zIdx, 3, false, true);
        modEolSpacingCost(box, zIdx, 3);
        // block for PDN (fixed obj)
        if (ps->getNet()->getType() == frNetEnum::frcPowerNet || ps->getNet()->getType() == frNetEnum::frcGroundNet) {
          modBlockedPlanar(box, zIdx, true);
          modBlockedVia(box, zIdx, true);
        }
      // snet
      } else if (obj->typeId() == frcVia) {
        if (QUICKDRCTEST) {
          auto via = static_cast<frVia*>(obj);
          cout <<"  initMazeCost_snet " <<via->getNet()->getName() <<endl;
        }
        box.set(boostb.min_corner().x(), boostb.min_corner().y(), boostb.max_corner().x(), boostb.max_corner().y());
        if (isRoutingLayer) {
          // assume only routing layer
          modMinSpacingCostPlaner(box, zIdx, 3);
          modMinSpacingCostVia(box, zIdx, 3, true,  false);
          modMinSpacingCostVia(box, zIdx, 3, false, false);
          modEolSpacingCost(box, zIdx, 3);
        } else {
          auto via = static_cast<frVia*>(obj);
          modAdjCutSpacingCost_fixedObj(box, via);

          modCutSpacingCost(box, zIdx, 3);
          modInterLayerCutSpacingCost(box, zIdx, 3, true);
          modInterLayerCutSpacingCost(box, zIdx, 3, false);
        }
      }
      // else if (obj->typeId() == frcBlockage) {
      //   if (QUICKDRCTEST) {
      //     //auto blk = static_cast<frBlockage*>(obj);
      //     cout <<"  initMazeCost_blockage block" <<endl;
      //   }
      //   box.set(boostb.min_corner().x(), boostb.min_corner().y(), boostb.max_corner().x(), boostb.max_corner().y());
      //   if (isRoutingLayer) {
      //     // assume only routing layer
      //     modMinSpacingCostPlaner(box, zIdx, 3, true);
      //     modMinSpacingCostVia(box, zIdx, 3, true,  false, true);
      //     modMinSpacingCostVia(box, zIdx, 3, false, false, true);
      //     modEolSpacingCost(box, zIdx, 3);
      //   } else {
      //     modCutSpacingCost(box, zIdx, 3, true);
      //     modInterLayerCutSpacingCost(box, zIdx, 3, true);
      //     modInterLayerCutSpacingCost(box, zIdx, 3, false);
      //   }
      // } else if (obj->typeId() == frcInstBlockage) {
      //   if (QUICKDRCTEST) {
      //     auto blk = static_cast<frInstBlockage*>(obj);
      //     cout <<"  initMazeCost_instBlockage " <<blk->getInst()->getName() <<"/OBS" <<endl;
      //   }
      //   box.set(boostb.min_corner().x(), boostb.min_corner().y(), boostb.max_corner().x(), boostb.max_corner().y());
      //   //double dbu = getDesign()->getTopBlock()->getDBUPerUU();
      //   //cout <<"inst blk here (" <<box.left()  / dbu <<", " <<box.bottom() / dbu <<") ("
      //   //                         <<box.right() / dbu <<", " <<box.top()    / dbu <<") "
      //   //     <<getDesign()->getTech()->getLayer(layerNum)->getName() <<endl;

      //   if (isRoutingLayer) {
      //     // assume only routing layer
      //     modMinSpacingCostPlaner(box, zIdx, 3, true);
      //     modMinSpacingCostVia(box, zIdx, 3, true,  false, true);
      //     modMinSpacingCostVia(box, zIdx, 3, false, false, true);
      //     modEolSpacingCost(box, zIdx, 3);
      //   } else {
      //     modCutSpacingCost(box, zIdx, 3, true);
      //     modInterLayerCutSpacingCost(box, zIdx, 3, true);
      //     modInterLayerCutSpacingCost(box, zIdx, 3, false);
      //   }
      // } else {
      //   cout <<"Warning: unsupported type in initMazeCost_fixedObj" <<endl;
      // }
    }
  }

  // assign terms to each subnet
  for (auto &[net, objs]: frNet2Terms) {
    // to remove once verify error will not be triggered
    if (owner2nets.find(net) == owner2nets.end()) {
      // cout << "Error: frNet with term(s) does not exist in owner2nets\n";
      // continue;
    } else {
      for (auto dNet: owner2nets[net]) {
        dNet->setFrNetTerms(objs);
      }
    }
    initMazeCost_terms(objs, true);
  }
}

void FlexDRWorker::initMazeCost_terms(const set<frBlockObject*> &objs, bool isAddPathCost, bool isSkipVia) {
  for (auto &obj: objs) {
    if (obj->typeId() == frcTerm) {
      auto term = static_cast<frTerm*>(obj);
      for (auto &uPin: term->getPins()) {
        auto pin = uPin.get();
        for (auto &uPinFig: pin->getFigs()) {
          auto pinFig = uPinFig.get();
          if (pinFig->typeId() == frcRect) {
            auto rpinRect = static_cast<frRect*>(pinFig);
            frLayerNum layerNum = rpinRect->getLayerNum();
            if (getTech()->getLayer(layerNum)->getType() != frLayerTypeEnum::ROUTING) {
              continue;
            }
            frMIdx zIdx;
            frRect instPinRect(*rpinRect);
            frBox box;
            instPinRect.getBBox(box);

            // add cost
            // bool isRoutingLayer = true;
            // if (getTech()->getLayer(layerNum)->getType() == frLayerTypeEnum::ROUTING) {
            //   isRoutingLayer = true;
            //   zIdx = gridGraph.getMazeZIdx(layerNum);
            // } else if (getTech()->getLayer(layerNum)->getType() == frLayerTypeEnum::CUT) {
            //   isRoutingLayer = false;
            //   if (getTech()->getBottomLayerNum() <= layerNum - 1 && getTech()->getLayer(layerNum - 1)->getType() == frLayerTypeEnum::ROUTING) {
            //     zIdx = gridGraph.getMazeZIdx(layerNum - 1);
            //   } else {
            //     continue;
            //   }
            // } else {
            //   continue;
            // }

            // frCoord bloatDist = getDesign()->getTech()->getLayer(layerNum)->getWidth();
            // initMazeCost_pin_helper(box, bloatDist, zIdx, isAddPathCost);
            bool isRoutingLayer = true;
            if (getTech()->getLayer(layerNum)->getType() == frLayerTypeEnum::ROUTING) {
              isRoutingLayer = true;
              zIdx = gridGraph.getMazeZIdx(layerNum);
            } else if (getTech()->getLayer(layerNum)->getType() == frLayerTypeEnum::CUT) {
              isRoutingLayer = false;
              if (getTech()->getBottomLayerNum() <= layerNum - 1 && getTech()->getLayer(layerNum - 1)->getType() == frLayerTypeEnum::ROUTING) {
                zIdx = gridGraph.getMazeZIdx(layerNum - 1);
              } else {
                continue;
              }
            } else {
              continue;
            }

            int type = isAddPathCost ? 3 : 2;

            if (isRoutingLayer) {
              modMinSpacingCostPlaner(box, zIdx, type);
              if (!isSkipVia) {
                modMinSpacingCostVia(box, zIdx, type, true,  false);
                modMinSpacingCostVia(box, zIdx, type, false, false);
              }
              modEolSpacingCost(box, zIdx, type);
            } else {
              modCutSpacingCost(box, zIdx, type);
              modInterLayerCutSpacingCost(box, zIdx, type, true);
              modInterLayerCutSpacingCost(box, zIdx, type, false);
            }
          } else {
            cout << "Error: initMazeCost_terms unsupported pinFig\n";
          }
        }
      }

    } else if (obj->typeId() == frcInstTerm) {
      auto instTerm = static_cast<frInstTerm*>(obj);
      auto inst = instTerm->getInst();
      frTransform xform;
      inst->getUpdatedXform(xform);

      for (auto &uPin:instTerm->getTerm()->getPins()) {
        auto pin = uPin.get();
        for (auto &uPinFig: pin->getFigs()) {
          auto pinFig = uPinFig.get();
          if (pinFig->typeId() == frcRect) {
            auto rpinRect = static_cast<frRect*>(pinFig);
            frLayerNum layerNum = rpinRect->getLayerNum();
            if (getTech()->getLayer(layerNum)->getType() != frLayerTypeEnum::ROUTING) {
              continue;
            }
            frMIdx zIdx;
            frRect instPinRect(*rpinRect);
            instPinRect.move(xform);
            frBox box;
            instPinRect.getBBox(box);

            // add cost
            bool isRoutingLayer = true;
            if (getTech()->getLayer(layerNum)->getType() == frLayerTypeEnum::ROUTING) {
              isRoutingLayer = true;
              zIdx = gridGraph.getMazeZIdx(layerNum);
            } else if (getTech()->getLayer(layerNum)->getType() == frLayerTypeEnum::CUT) {
              isRoutingLayer = false;
              if (getTech()->getBottomLayerNum() <= layerNum - 1 && getTech()->getLayer(layerNum - 1)->getType() == frLayerTypeEnum::ROUTING) {
                zIdx = gridGraph.getMazeZIdx(layerNum - 1);
              } else {
                continue;
              }
            } else {
              continue;
            }

            int type = isAddPathCost ? 3 : 2;

            if (isRoutingLayer) {
              modMinSpacingCostPlaner(box, zIdx, type);
              if (!isSkipVia) {
                modMinSpacingCostVia(box, zIdx, type, true,  false);
                modMinSpacingCostVia(box, zIdx, type, false, false);
              }
              modEolSpacingCost(box, zIdx, type);
            } else {
              modCutSpacingCost(box, zIdx, type);
              modInterLayerCutSpacingCost(box, zIdx, type, true);
              modInterLayerCutSpacingCost(box, zIdx, type, false);
            }
            // temporary solution, only add cost around macro pins
            if (inst->getRefBlock()->getMacroClass() == MacroClassEnum::BLOCK ||
                inst->getRefBlock()->getMacroClass() == MacroClassEnum::PAD ||
                inst->getRefBlock()->getMacroClass() == MacroClassEnum::PAD_POWER ||
                inst->getRefBlock()->getMacroClass() == MacroClassEnum::RING) {
              modMinimumcutCostVia(box, zIdx, type, true);
              modMinimumcutCostVia(box, zIdx, type, false);
            }
          } else {
            cout << "Error: initMazeCost_terms unsupported pinFig\n";
          }
        }
      }
    } else {
      cout << "Error: unexpected obj type in initMazeCost_terms\n";
    }
  }
}

void FlexDRWorker::initMazeCost_planarTerm() {
  vector<rq_rptr_value_t<frBlockObject> > result;
  frBox box;
  // frCoord width = 0;
  frMIdx  zIdx = 0;
  for (auto layerNum = getTech()->getBottomLayerNum(); layerNum <= getTech()->getTopLayerNum(); ++layerNum) {
    result.clear();
    if (getTech()->getLayer(layerNum)->getType() != frLayerTypeEnum::ROUTING) {
      continue;
    }
    zIdx = gridGraph.getMazeZIdx(layerNum);
    // auto width = getTech()->getLayer(layerNum)->getWidth();
    getRegionQuery()->query(getExtBox(), layerNum, result);
    for (auto &[boostb, obj]: result) {
      // term no bloat
      if (obj->typeId() == frcTerm) {
        box.set(boostb.min_corner().x(), boostb.min_corner().y(), boostb.max_corner().x(), boostb.max_corner().y());
        FlexMazeIdx mIdx1, mIdx2;
        gridGraph.getIdxBox(mIdx1, mIdx2, box);
        bool isPinRectHorz = (box.right() - box.left()) > (box.top() - box.bottom());
        for (int i = mIdx1.x(); i <= mIdx2.x(); i++) {
          for (int j = mIdx1.y(); j <= mIdx2.y(); j++) {
            FlexMazeIdx mIdx(i, j, zIdx);
            gridGraph.setBlocked(i, j, zIdx, frDirEnum::U);
            gridGraph.setBlocked(i, j, zIdx, frDirEnum::D);
            if (isPinRectHorz) {
              gridGraph.setBlocked(i, j, zIdx, frDirEnum::N);
              gridGraph.setBlocked(i, j, zIdx, frDirEnum::S);
              // initMazeCost_ap_planarGrid_helper(mIdx, frDirEnum::N, 0, true);
              // initMazeCost_ap_planarGrid_helper(mIdx, frDirEnum::S, 0, true);
            } else {
              gridGraph.setBlocked(i, j, zIdx, frDirEnum::W);
              gridGraph.setBlocked(i, j, zIdx, frDirEnum::E);
              // initMazeCost_ap_planarGrid_helper(mIdx, frDirEnum::W, 0, true);
              // initMazeCost_ap_planarGrid_helper(mIdx, frDirEnum::E, 0, true);
            }
          }
        }
      }
      // else if (obj->typeId() == frcInstTerm) {
      //   if (layerNum <= VIA_ACCESS_LAYERNUM) {
      //     continue;
      //   }
      //   box.set(boostb.min_corner().x(), boostb.min_corner().y(), boostb.max_corner().x(), boostb.max_corner().y());
      //   auto pinWidth = min(box.right() - box.left(), box.top() - box.bottom());
      //   if (pinWidth >= width * 2) {
      //     continue;
      //   }
      //   bool isPinRectHorz = (box.right() - box.left()) > (box.top() - box.bottom());
      //   FlexMazeIdx mIdx1, mIdx2;
      //   gridGraph.getIdxBox(mIdx1, mIdx2, box);
      //   for (int i = mIdx1.x(); i <= mIdx2.x(); i++) {
      //     for (int j = mIdx1.y(); j <= mIdx2.y(); j++) {
      //       FlexMazeIdx mIdx(i, j, zIdx);
      //       gridGraph.setBlocked(i, j, zIdx, frDirEnum::U);
      //       gridGraph.setBlocked(i, j, zIdx, frDirEnum::D);
      //       if (isPinRectHorz) {
      //         gridGraph.setBlocked(i, j, zIdx, frDirEnum::N);
      //         gridGraph.setBlocked(i, j, zIdx, frDirEnum::S);
      //         initMazeCost_ap_planarGrid_helper(mIdx, frDirEnum::E, 10 * width, false);
      //         initMazeCost_ap_planarGrid_helper(mIdx, frDirEnum::W, 10 * width, false);
      //       } else {
      //         gridGraph.setBlocked(i, j, zIdx, frDirEnum::W);
      //         gridGraph.setBlocked(i, j, zIdx, frDirEnum::E);
      //         initMazeCost_ap_planarGrid_helper(mIdx, frDirEnum::N, 10 * width, false);
      //         initMazeCost_ap_planarGrid_helper(mIdx, frDirEnum::S, 10 * width, false);
      //       }
      //     }
      //   }
      // }
    }
  }
}

// void FlexDRWorker::initMazeCost_pin() {
//   vector<rq_rptr_value_t<frBlockObject> > result;
//   frBox box;
//   //frCoord width = 0;
//   frCoord bloatDist = 0;
//   frMIdx  zIdx = 0;
//   for (auto layerNum = getTech()->getBottomLayerNum(); layerNum <= getTech()->getTopLayerNum(); ++layerNum) {
//     bool isRoutingLayer = true;
//     result.clear();
//     if (getTech()->getLayer(layerNum)->getType() == frLayerTypeEnum::ROUTING) {
//       isRoutingLayer = true;
//       zIdx = gridGraph.getMazeZIdx(layerNum);
//     } else if (getTech()->getLayer(layerNum)->getType() == frLayerTypeEnum::CUT) {
//       isRoutingLayer = false;
//       if (getTech()->getBottomLayerNum() <= layerNum - 1 && getTech()->getLayer(layerNum - 1)->getType() == frLayerTypeEnum::ROUTING) {
//         zIdx = gridGraph.getMazeZIdx(layerNum - 1);
//       } else {
//         continue;
//       }
//     } else {
//       continue;
//     }
//     //width = getTech()->getLayer(layerNum)->getWidth();
//     getRegionQuery()->query(getExtBox(), layerNum, result);
//     for (auto &[boostb, obj]: result) {
//       // term no bloat
//       if (obj->typeId() == frcTerm) {
//         // box.set(boostb.min_corner().x()+1, boostb.min_corner().y()+1, boostb.max_corner().x()-1, boostb.max_corner().y()-1);
//         box.set(boostb.min_corner().x(), boostb.min_corner().y(), boostb.max_corner().x(), boostb.max_corner().y());
//         // bloatDist = 0;
//         bloatDist = getDesign()->getTech()->getLayer(layerNum)->getWidth() / 2;
//         initMazeCost_pin_helper(box, bloatDist, zIdx);
//         // add to owner2pins for net-based shape cost manipulation
//         if (static_cast<frTerm*>(obj)->hasNet()) {
//           owner2pins[static_cast<frTerm*>(obj)->getNet()].push_back(make_pair(obj, make_pair(zIdx, box)));
//         }
//       // instterm bloat
//       } else if (obj->typeId() == frcInstTerm) {
//         box.set(boostb.min_corner().x(), boostb.min_corner().y(), boostb.max_corner().x(), boostb.max_corner().y());
//         // assume only routing layer
//         if (QUICKDRCTEST) {
//           auto instTerm = static_cast<frInstTerm*>(obj);
//           cout <<"  initMazeCost_pin " <<instTerm->getInst()->getName() <<"/" <<instTerm->getTerm()->getName() <<endl;
//         }
//         if (isRoutingLayer) {
//           modMinSpacingCostPlaner(box, zIdx, 3);
//           modMinSpacingCostVia(box, zIdx, 3, true,  false);
//           modMinSpacingCostVia(box, zIdx, 3, false, false);
//           modEolSpacingCost(box, zIdx, 3);
//         } else {
//           modCutSpacingCost(box, zIdx, 3);
//           modInterLayerCutSpacingCost(box, zIdx, 3, true);
//           modInterLayerCutSpacingCost(box, zIdx, 3, false);
//         }
//         // temporary solution, only add cost around macro pins
//         if (static_cast<frInstTerm*>(obj)->getInst()->getRefBlock()->getMacroClass() == MacroClassEnum::BLOCK ||
//             static_cast<frInstTerm*>(obj)->getInst()->getRefBlock()->getMacroClass() == MacroClassEnum::PAD ||
//             static_cast<frInstTerm*>(obj)->getInst()->getRefBlock()->getMacroClass() == MacroClassEnum::PAD_POWER ||
//             static_cast<frInstTerm*>(obj)->getInst()->getRefBlock()->getMacroClass() == MacroClassEnum::RING) {
//           modMinimumcutCostVia(box, zIdx, 3, true);
//           modMinimumcutCostVia(box, zIdx, 3, false);
//         }
//         // add to owner2pins for net-based shape cost manipulation
//         if (static_cast<frInstTerm*>(obj)->hasNet()) {
//           owner2pins[static_cast<frInstTerm*>(obj)->getNet()].push_back(make_pair(obj, make_pair(zIdx, box)));
//         }
//       // snet
//       } else if (obj->typeId() == frcPathSeg) {
//         if (QUICKDRCTEST) {
//           auto ps = static_cast<frPathSeg*>(obj);
//           cout <<"  initMazeCost_snet " <<ps->getNet()->getName() <<endl;
//         }
//         box.set(boostb.min_corner().x(), boostb.min_corner().y(), boostb.max_corner().x(), boostb.max_corner().y());
//         // assume only routing layer
//         modMinSpacingCostPlaner(box, zIdx, 3);
//         modMinSpacingCostVia(box, zIdx, 3, true,  true);
//         modMinSpacingCostVia(box, zIdx, 3, false, true);
//         modEolSpacingCost(box, zIdx, 3);
//       // snet
//       } else if (obj->typeId() == frcVia) {
//         if (QUICKDRCTEST) {
//           auto via = static_cast<frVia*>(obj);
//           cout <<"  initMazeCost_snet " <<via->getNet()->getName() <<endl;
//         }
//         box.set(boostb.min_corner().x(), boostb.min_corner().y(), boostb.max_corner().x(), boostb.max_corner().y());
//         if (isRoutingLayer) {
//           // assume only routing layer
//           modMinSpacingCostPlaner(box, zIdx, 3);
//           modMinSpacingCostVia(box, zIdx, 3, true,  false);
//           modMinSpacingCostVia(box, zIdx, 3, false, false);
//           modEolSpacingCost(box, zIdx, 3);
//         } else {
//           modCutSpacingCost(box, zIdx, 3);
//           modInterLayerCutSpacingCost(box, zIdx, 3, true);
//           modInterLayerCutSpacingCost(box, zIdx, 3, false);
//         }
//       } else if (obj->typeId() == frcBlockage) {
//         if (QUICKDRCTEST) {
//           //auto blk = static_cast<frBlockage*>(obj);
//           cout <<"  initMazeCost_blockage block" <<endl;
//         }
//         box.set(boostb.min_corner().x(), boostb.min_corner().y(), boostb.max_corner().x(), boostb.max_corner().y());
//         if (isRoutingLayer) {
//           // assume only routing layer
//           modMinSpacingCostPlaner(box, zIdx, 3, true);
//           modMinSpacingCostVia(box, zIdx, 3, true,  false, true);
//           modMinSpacingCostVia(box, zIdx, 3, false, false, true);
//           //modEolSpacingCost(box, zIdx, 3); // OBS do not have eol
//         } else {
//           modCutSpacingCost(box, zIdx, 3, true);
//           modInterLayerCutSpacingCost(box, zIdx, 3, true);
//           modInterLayerCutSpacingCost(box, zIdx, 3, false);
//         }
//       } else if (obj->typeId() == frcInstBlockage) {
//         if (QUICKDRCTEST) {
//           auto blk = static_cast<frInstBlockage*>(obj);
//           cout <<"  initMazeCost_instBlockage " <<blk->getInst()->getName() <<"/OBS" <<endl;
//         }
//         box.set(boostb.min_corner().x(), boostb.min_corner().y(), boostb.max_corner().x(), boostb.max_corner().y());
//         //double dbu = getDesign()->getTopBlock()->getDBUPerUU();
//         //cout <<"inst blk here (" <<box.left()  / dbu <<", " <<box.bottom() / dbu <<") ("
//         //                         <<box.right() / dbu <<", " <<box.top()    / dbu <<") "
//         //     <<getDesign()->getTech()->getLayer(layerNum)->getName() <<endl;

//         if (isRoutingLayer) {
//           // assume only routing layer
//           modMinSpacingCostPlaner(box, zIdx, 3, true);
//           modMinSpacingCostVia(box, zIdx, 3, true,  false, true);
//           modMinSpacingCostVia(box, zIdx, 3, false, false, true);
//           //modEolSpacingCost(box, zIdx, 3); // OBS do not have eol
//         } else {
//           modCutSpacingCost(box, zIdx, 3, true);
//           modInterLayerCutSpacingCost(box, zIdx, 3, true);
//           modInterLayerCutSpacingCost(box, zIdx, 3, false);
//         }
//       } else {
//         cout <<"Warning: unsupported type in initMazeCost_pin" <<endl;
//       }
//     }
//   }
// }

void FlexDRWorker::addToCostGrids(const Rectangle &region, std::set<std::pair<frMIdx, frMIdx> > &costGrids) {
  frMIdx startXIdx, endXIdx, startYIdx, endYIdx;
  startXIdx = gridGraph.getMazeXIdx(xl(region));
  endXIdx = gridGraph.getMazeXIdx(xh(region));
  startYIdx = gridGraph.getMazeYIdx(yl(region));
  endYIdx = gridGraph.getMazeYIdx(yh(region));
  frMIdx xDim, yDim, zDim;
  gridGraph.getDim(xDim,yDim,zDim);
  xDim -= 1;
  yDim -= 1;
  zDim -= 1;
  for (auto currXIdx = startXIdx; currXIdx < min(endXIdx, xDim); ++currXIdx) {
    for (auto currYIdx = startYIdx; currYIdx < min(endYIdx, yDim); ++currYIdx) {
      costGrids.insert(make_pair(currXIdx, currYIdx));
    }
  }
}

void FlexDRWorker::initMazeCost_connFig() {
  int cnt = 0;
  for (auto &net: nets) {
    for (auto &connFig: net->getExtConnFigs()) {
      if (QUICKDRCTEST) {
        cout <<"  initMazeCost_connFig " <<net->getFrNet()->getName() <<" extConnFigs";
      }
      addPathCost(connFig.get());
      cnt++;
    }
    for (auto &connFig: net->getRouteConnFigs()) {
      if (QUICKDRCTEST) {
        cout <<"  initMazeCost_connFig " <<net->getFrNet()->getName() <<" routeConnFigs";
      }
      addPathCost(connFig.get());
      cnt++;
    }
  }
  //cout <<"init " <<cnt <<" connfig costs" <<endl;
}

void FlexDRWorker::initMazeCost_via_helper(drNet* net, bool isAddPathCost) {
  unique_ptr<drVia> via = nullptr;
  frPoint bp;
  for (auto &pin: net->getPins()) {
    if (pin->getFrTerm() == nullptr) {
      continue;
    }
    // MACRO pin does not prefer via access
    // bool macroPinViaBlock = false;
    auto dPinTerm = pin->getFrTerm();
    if (dPinTerm->typeId() == frcInstTerm) {
      frInstTerm *instTerm = static_cast<frInstTerm*>(dPinTerm);
      frInst *inst = instTerm->getInst();
      if (inst->getRefBlock()->getMacroClass() == MacroClassEnum::BLOCK ||
          inst->getRefBlock()->getMacroClass() == MacroClassEnum::PAD ||
          inst->getRefBlock()->getMacroClass() == MacroClassEnum::PAD_POWER ||
          inst->getRefBlock()->getMacroClass() == MacroClassEnum::RING) {
        continue;
      }
    }

    drAccessPattern *minCostAP = nullptr;
    for (auto &ap: pin->getAccessPatterns()) {
      if (ap->hasAccessViaDef(frDirEnum::U)) {
        if (minCostAP == nullptr) {
          minCostAP = ap.get();
        }
        if (ap->getPinCost() < minCostAP->getPinCost()) {
          minCostAP = ap.get();
          if (ap->getPinCost() == 0) {
            break;
          }
        }
      }
    }

    if (!minCostAP) {
      continue;
    }

    // if ((isInitDR() || getDRIter() <= 1) && isAddPathCost == false && ap->getPinCost() != 0) {
    //   continue;
    // }
    minCostAP->getPoint(bp);
    auto lNum = minCostAP->getBeginLayerNum();
    frViaDef* viaDef = minCostAP->getAccessViaDef();
    via = make_unique<drVia>(viaDef);
    via->setOrigin(bp);
    via->addToNet(net);
    initMazeIdx_connFig(via.get());
    FlexMazeIdx bi, ei;
    via->getMazeIdx(bi, ei);
    if (QUICKDRCTEST) {
      cout <<"  initMazeCost_via_helper @("
           <<bp.x() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<", "
           <<bp.y() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<") "
           <<getTech()->getLayer(lNum)->getName() <<" "
           <<net->getFrNet()->getName() <<" " <<via->getViaDef()->getName();
    }
    if (isAddPathCost) {
      addPathCost(via.get());
    } else {
      subPathCost(via.get());
    }
  }
}

// TODO: replace l1Box / l2Box calculation with via get bounding box function
void FlexDRWorker::initMazeCost_minCut_helper(drNet *net, bool isAddPathCost) {
  int modType = isAddPathCost ? 1 : 0;
  for (auto &connFig: net->getExtConnFigs()) {
    if (QUICKDRCTEST) {
      cout << "  initMazeCost_minCut_helper " << net->getFrNet()->getName();
    }
    if (connFig->typeId() == drcVia) {
      auto via = static_cast<drVia*>(connFig.get());
      frBox l1Box, l2Box;
      frTransform xform;
      via->getTransform(xform);

      auto l1Num = via->getViaDef()->getLayer1Num();
      auto l1Fig = (via->getViaDef()->getLayer1Figs()[0].get());
      l1Fig->getBBox(l1Box);
      l1Box.transform(xform);
      modMinimumcutCostVia(l1Box, gridGraph.getMazeZIdx(l1Num), modType, true);
      modMinimumcutCostVia(l1Box, gridGraph.getMazeZIdx(l1Num), modType, false);

      auto l2Num = via->getViaDef()->getLayer2Num();
      auto l2Fig = (via->getViaDef()->getLayer2Figs()[0].get());
      l2Fig->getBBox(l2Box);
      l2Box.transform(xform);
      modMinimumcutCostVia(l2Box, gridGraph.getMazeZIdx(l2Num), modType, true);
      modMinimumcutCostVia(l2Box, gridGraph.getMazeZIdx(l2Num), modType, false);
    }
  }
}

void FlexDRWorker::initMazeCost_boundary_helper(drNet* net, bool isAddPathCost) {
  // do not check same-net rules between ext and route objs to avoid pessimism
  for (auto &connFig: net->getExtConnFigs()) {
    if (QUICKDRCTEST) {
      cout <<"  initMazeCost_boundary_helper " <<net->getFrNet()->getName();
    }
    if (isAddPathCost) {
      addPathCost(connFig.get());
    } else {
      subPathCost(connFig.get());
    }
    //if (connFig->typeId() == drcPathSeg) {
    //  auto obj = static_cast<drPathSeg*>(connFig.get());
    //  frPoint bp, ep;
    //  obj->getPoints(bp, ep);
    //  auto &box = getRouteBox();
    //  frCoord dxbp = max(max(box.left()   - bp.x(), bp.x() - box.right()), 0);
    //  frCoord dybp = max(max(box.bottom() - bp.y(), bp.y() - box.top()),   0);
    //  frCoord dxep = max(max(box.left()   - ep.x(), ep.x() - box.right()), 0);
    //  frCoord dyep = max(max(box.bottom() - ep.y(), ep.y() - box.top()),   0);
    //  // boundary segment as if it does not exist
    //  if (dxbp + dybp == 0 || dxep + dyep == 0) {
    //    if (TEST) {
    //      cout <<"  initMazeCost_boundary_helper true bound dist(bp, ep) = ("
    //           <<dxbp <<", " <<dybp <<") ("
    //           <<dxep <<", " <<dyep <<") "
    //           <<net->getFrNet()->getName();
    //    }
    //    if (isAddPathCost) {
    //      addPathCost(obj);
    //    } else {
    //      subPathCost(obj);
    //    }
    //  } else {
    //    if (TEST) {
    //      FlexMazeIdx bi, ei;
    //      obj->getMazeIdx(bi, ei);
    //      cout <<"  initMazeCost_boundary_helper true bound not entered dist(bp, ep) = ("
    //           <<dxbp <<", " <<dybp <<") ("
    //           <<dxep <<", " <<dyep <<") "
    //           <<net->getFrNet()->getName() <<" "
    //           <<bi <<" -- " <<ei <<endl;
    //    }
    //  }
    // via as if same-net metal spacing does not exist,
    // e.g., via eol on metal layer may be false because metal is connected
    //   --> DRC engine to add cost if true eol
    // currently prl and tw are also included to avoid pessimistism
    // after adding via spacing rule, addPathCost should add an argument to allow only metal rules
    // via spacing should still be applied
    //} else if (connFig->typeId() == drcVia) {
    //  auto obj = static_cast<drVia*>(connFig.get());
    //  if (TEST) {
    //    cout <<"  initMazeCost_boundary_helper false bound " <<net->getFrNet()->getName();
    //  }
    //  if (isAddPathCost) {
    //    addPathCost(obj);
    //  } else {
    //    subPathCost(obj);
    //  }
    //}
  }
}
