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
#include "gc/FlexGC.h"
#include <chrono>
#include <boost/multiprecision/cpp_int.hpp>
#include <algorithm>
#include <random>

using namespace std;
using namespace fr;

inline frCoord FlexDRWorker::pt2boxDistSquare(const frPoint &pt, const frBox &box) {
  frCoord dx = max(max(box.left()   - pt.x(), pt.x() - box.right()), 0);
  frCoord dy = max(max(box.bottom() - pt.y(), pt.y() - box.top()),   0);
  return dx * dx + dy * dy;
}

inline frCoord FlexDRWorker::box2boxDistSquare(const frBox &box1, const frBox &box2, frCoord &dx, frCoord &dy) {
  dx = max(max(box1.left(), box2.left())     - min(box1.right(), box2.right()), 0);
  dy = max(max(box1.bottom(), box2.bottom()) - min(box1.top(), box2.top()),     0);
  return dx * dx + dy * dy;
}

// prlx = -dx, prly = -dy
// dx > 0 : disjoint in x; dx = 0 : touching in x; dx < 0 : overlap in x
inline frCoord FlexDRWorker::box2boxDistSquareNew(const frBox &box1, const frBox &box2, frCoord &dx, frCoord &dy) {
  dx = max(box1.left(), box2.left())     - min(box1.right(), box2.right());
  dy = max(box1.bottom(), box2.bottom()) - min(box1.top(), box2.top());
  return max(dx, 0) * max(dx, 0) + max(dy, 0) * max(dy, 0);
}

void FlexDRWorker::modViaForbiddenThrough(const FlexMazeIdx &bi, const FlexMazeIdx &ei, int type) {
  // auto lNum = gridGraph.getLayerNum(bi.z());
  bool isHorz = (bi.y() == ei.y());

  bool isLowerViaForbidden = getTech()->isViaForbiddenThrough(bi.z(), true, isHorz);
  bool isUpperViaForbidden = getTech()->isViaForbiddenThrough(bi.z(), false, isHorz);

  if (isHorz) {
    for (int xIdx = bi.x(); xIdx < ei.x(); xIdx++) {
      if (isLowerViaForbidden) {
        switch(type) {
          case 0:
            gridGraph.subDRCCostVia(xIdx, bi.y(), bi.z() - 1); // safe access
            break;
          case 1:
            gridGraph.addDRCCostVia(xIdx, bi.y(), bi.z() - 1); // safe access
            break;
          case 2:
            gridGraph.subShapeCostVia(xIdx, bi.y(), bi.z() - 1); // safe access
            break;
          case 3:
            gridGraph.addShapeCostVia(xIdx, bi.y(), bi.z() - 1); // safe access
            break;
          default:
            ;
        }
      }

      if (isUpperViaForbidden) {
        switch(type) {
          case 0:
            gridGraph.subDRCCostVia(xIdx, bi.y(), bi.z()); // safe access
            break;
          case 1:
            gridGraph.addDRCCostVia(xIdx, bi.y(), bi.z()); // safe access
            break;
          case 2:
            gridGraph.subShapeCostVia(xIdx, bi.y(), bi.z()); // safe access
            break;
          case 3:
            gridGraph.addShapeCostVia(xIdx, bi.y(), bi.z()); // safe access
            break;
          default:
            ;
        }
      }
    }
  } else {
    for (int yIdx = bi.y(); yIdx < ei.y(); yIdx++) {
      if (isLowerViaForbidden) {
        switch(type) {
          case 0:
            gridGraph.subDRCCostVia(bi.x(), yIdx, bi.z() - 1); // safe access
            break;
          case 1:
            gridGraph.addDRCCostVia(bi.x(), yIdx, bi.z() - 1); // safe access
            break;
          case 2:
            gridGraph.subShapeCostVia(bi.x(), yIdx, bi.z() - 1); // safe access
            break;
          case 3:
            gridGraph.addShapeCostVia(bi.x(), yIdx, bi.z() - 1); // safe access
            break;
          default:
            ;
        }
      }

      if (isUpperViaForbidden) {
        switch(type) {
          case 0:
            gridGraph.subDRCCostVia(bi.x(), yIdx, bi.z()); // safe access
            break;
          case 1:
            gridGraph.addDRCCostVia(bi.x(), yIdx, bi.z()); // safe access
            break;
          case 2:
            gridGraph.subShapeCostVia(bi.x(), yIdx, bi.z()); // safe access
            break;
          case 3:
            gridGraph.addShapeCostVia(bi.x(), yIdx, bi.z()); // safe access
            break;
          default:
            ;
        }
      }
    }
  }
}

void FlexDRWorker::modBlockedPlanar(const frBox &box, frMIdx z, bool setBlock) {
  FlexMazeIdx mIdx1;
  FlexMazeIdx mIdx2;
  gridGraph.getIdxBox(mIdx1, mIdx2, box);
  for (int i = mIdx1.x(); i <= mIdx2.x(); i++) {
    for (int j = mIdx1.y(); j <= mIdx2.y(); j++) {
      if (setBlock) {
        gridGraph.setBlocked(i, j, z, frDirEnum::E);
        gridGraph.setBlocked(i, j, z, frDirEnum::N);
        gridGraph.setBlocked(i, j, z, frDirEnum::W);
        gridGraph.setBlocked(i, j, z, frDirEnum::S);
      } else {
        gridGraph.resetBlocked(i, j, z, frDirEnum::E);
        gridGraph.resetBlocked(i, j, z, frDirEnum::N);
        gridGraph.resetBlocked(i, j, z, frDirEnum::W);
        gridGraph.resetBlocked(i, j, z, frDirEnum::S);
      }
    }
  }
}

void FlexDRWorker::modBlockedVia(const frBox &box, frMIdx z, bool setBlock) {
  FlexMazeIdx mIdx1;
  FlexMazeIdx mIdx2;
  gridGraph.getIdxBox(mIdx1, mIdx2, box);
  for (int i = mIdx1.x(); i <= mIdx2.x(); i++) {
    for (int j = mIdx1.y(); j <= mIdx2.y(); j++) {
      if (setBlock) {
        gridGraph.setBlocked(i, j, z, frDirEnum::U);
        gridGraph.setBlocked(i, j, z, frDirEnum::D);
      } else {
        gridGraph.resetBlocked(i, j, z, frDirEnum::U);
        gridGraph.resetBlocked(i, j, z, frDirEnum::D);
      }
    }
  }
}

/*inline*/ void FlexDRWorker::modMinSpacingCostPlaner(const frBox &box, frMIdx z, int type, bool isBlockage) {
  auto lNum = gridGraph.getLayerNum(z);
  // obj1 = curr obj
  frCoord width1  = box.width();
  frCoord length1 = box.length();
  // obj2 = other obj
  // layer default width
  frCoord width2     = getDesign()->getTech()->getLayer(lNum)->getWidth();
  frCoord halfwidth2 = width2 / 2;
  // spacing value needed
  frCoord bloatDist = 0;
  auto con = getDesign()->getTech()->getLayer(lNum)->getMinSpacing();
  if (con) {
    if (con->typeId() == frConstraintTypeEnum::frcSpacingConstraint) {
      bloatDist = static_cast<frSpacingConstraint*>(con)->getMinSpacing();
    } else if (con->typeId() == frConstraintTypeEnum::frcSpacingTablePrlConstraint) {
      bloatDist = (isBlockage && getTech()->useMinSpacingForObstructions()) ? static_cast<frSpacingTablePrlConstraint*>(con)->findMin() :
                               static_cast<frSpacingTablePrlConstraint*>(con)->find(max(width1, width2), length1);
    } else if (con->typeId() == frConstraintTypeEnum::frcSpacingTableTwConstraint) {
      bloatDist = (isBlockage && getTech()->useMinSpacingForObstructions()) ? static_cast<frSpacingTableTwConstraint*>(con)->findMin() :
                               static_cast<frSpacingTableTwConstraint*>(con)->find(width1, width2, length1);
    } else {
      cout <<"Warning: min spacing rule not supporterd" <<endl;
      return;
    }
  } else {
    cout <<"Warning: no min spacing rule" <<endl;
    return;
  }
  // if (isBlockage && (!getTech()->useMinSpacingForObstructions())) {
  //   bloatDist = 0;
  // }
  frCoord bloatDistSquare = bloatDist * bloatDist;

  FlexMazeIdx mIdx1;
  FlexMazeIdx mIdx2;
  // assumes width always > 2
  frBox bx(box.left()   - bloatDist - halfwidth2 + 1, box.bottom() - bloatDist - halfwidth2 + 1,
           box.right()  + bloatDist + halfwidth2 - 1, box.top()    + bloatDist + halfwidth2 - 1);
  gridGraph.getIdxBox(mIdx1, mIdx2, bx);
  //if (!isInitDR()) {
  //  cout <<" box " <<box <<" bloatDist " <<bloatDist <<" bx " <<bx <<endl;
  //  cout <<" midx1/2 (" <<mIdx1.x() <<", " <<mIdx1.y() <<") ("
  //                      <<mIdx2.x() <<", " <<mIdx2.y() <<") (" <<endl;
  //}

  frPoint pt, pt1, pt2, pt3, pt4;
  frCoord distSquare = 0;
  int cnt = 0;
  for (int i = mIdx1.x(); i <= mIdx2.x(); i++) {
    for (int j = mIdx1.y(); j <= mIdx2.y(); j++) {
      gridGraph.getPoint(pt, i, j);
      pt1.set(pt.x() + halfwidth2, pt.y() - halfwidth2);
      pt2.set(pt.x() + halfwidth2, pt.y() + halfwidth2);
      pt3.set(pt.x() - halfwidth2, pt.y() - halfwidth2);
      pt4.set(pt.x() - halfwidth2, pt.y() + halfwidth2);
      distSquare = min(pt2boxDistSquare(pt1, box), pt2boxDistSquare(pt2, box));
      distSquare = min(pt2boxDistSquare(pt3, box), distSquare);
      distSquare = min(pt2boxDistSquare(pt4, box), distSquare);
      if (distSquare < bloatDistSquare) {
        //if (isAddPathCost) {
        //  gridGraph.addDRCCostPlanar(i, j, z); // safe access
        //} else {
        //  gridGraph.subDRCCostPlanar(i, j, z); // safe access
        //}
        switch(type) {
          case 0:
            gridGraph.subDRCCostPlanar(i, j, z); // safe access
            break;
          case 1:
            gridGraph.addDRCCostPlanar(i, j, z); // safe access
            break;
          case 2:
            gridGraph.subShapeCostPlanar(i, j, z); // safe access
            break;
          case 3:
            gridGraph.addShapeCostPlanar(i, j, z); // safe access
            break;
          default:
            ;
        }
        if (QUICKDRCTEST) {
          cout <<"    (" <<i <<", " <<j <<", " <<z <<") minSpc planer" <<endl;
        }
        cnt++;
        //if (!isInitDR()) {
        //  cout <<" planer find viol mIdx (" <<i <<", " <<j <<") " <<pt <<endl;
        //}
      }
    }
  }
  //cout <<"planer mod " <<cnt <<" edges" <<endl;
}

/*inline*/ void FlexDRWorker::modMinSpacingCost(drNet* net, const frBox &box, frMIdx z, int type, bool isCurrPs) {
  auto lNum = gridGraph.getLayerNum(z);
  // obj1 = curr obj
  frCoord width1  = box.width();
  frCoord length1 = box.length();
  // obj2 planar = other obj
  // layer default width
  frCoord width2planar     = getDesign()->getTech()->getLayer(lNum)->getWidth();
  frCoord halfwidth2planar = width2planar / 2;
  // obj2 viaL = other obj
  frViaDef* viaDefL = (lNum > getDesign()->getTech()->getBottomLayerNum()) ?
                      getDesign()->getTech()->getLayer(lNum-1)->getDefaultViaDef() :
                      nullptr;
  frVia viaL(viaDefL);
  frBox viaBoxL(0,0,0,0);
  if (viaDefL) {
    viaL.getLayer2BBox(viaBoxL);
  }
  frCoord width2viaL  = viaBoxL.width();
  frCoord length2viaL = viaBoxL.length();
  // obj2 viaU = other obj
  frViaDef* viaDefU = (lNum < getDesign()->getTech()->getTopLayerNum()) ?
                      getDesign()->getTech()->getLayer(lNum+1)->getDefaultViaDef() :
                      nullptr;
  frVia viaU(viaDefU);
  frBox viaBoxU(0,0,0,0);
  if (viaDefU) {
    viaU.getLayer1BBox(viaBoxU);
  }
  frCoord width2viaU  = viaBoxU.width();
  frCoord length2viaU = viaBoxU.length();

  // spacing value needed
  frCoord bloatDistPlanar = 0;
  frCoord bloatDistViaL   = 0;
  frCoord bloatDistViaU   = 0;
  auto con = getDesign()->getTech()->getLayer(lNum)->getMinSpacing();
  if (con) {
    if (con->typeId() == frConstraintTypeEnum::frcSpacingConstraint) {
      bloatDistPlanar = static_cast<frSpacingConstraint*>(con)->getMinSpacing();
      bloatDistViaL   = static_cast<frSpacingConstraint*>(con)->getMinSpacing();
      bloatDistViaU   = static_cast<frSpacingConstraint*>(con)->getMinSpacing();
    } else if (con->typeId() == frConstraintTypeEnum::frcSpacingTablePrlConstraint) {
      bloatDistPlanar = static_cast<frSpacingTablePrlConstraint*>(con)->find(max(width1, width2planar), length1);
      bloatDistViaL   = static_cast<frSpacingTablePrlConstraint*>(con)->find(max(width1, width2viaL), isCurrPs ? length2viaL : min(length1, length2viaL));
      bloatDistViaU   = static_cast<frSpacingTablePrlConstraint*>(con)->find(max(width1, width2viaU), isCurrPs ? length2viaU : min(length1, length2viaU));
    } else if (con->typeId() == frConstraintTypeEnum::frcSpacingTableTwConstraint) {
      bloatDistPlanar = static_cast<frSpacingTableTwConstraint*>(con)->find(width1, width2planar, length1);
      bloatDistViaL   = static_cast<frSpacingTableTwConstraint*>(con)->find(width1, width2viaL, isCurrPs ? length2viaL : min(length1, length2viaL));
      bloatDistViaU   = static_cast<frSpacingTableTwConstraint*>(con)->find(width1, width2viaU, isCurrPs ? length2viaU : min(length1, length2viaU));
    } else {
      cout <<"Warning: min spacing rule not supporterd" <<endl;
      return;
    }
  } else {
    cout <<"Warning: no min spacing rule" <<endl;
    return;
  }

  // other obj eol spc to curr obj
  // no need to bloat eolWithin because eolWithin always < minSpacing
  frCoord bloatDistEolX = 0;
  frCoord bloatDistEolY = 0;
  for (auto con: getDesign()->getTech()->getLayer(lNum)->getEolSpacing()) {
    auto eolSpace  = con->getMinSpacing();
    auto eolWidth  = con->getEolWidth();
    // eol up and down
    if (viaDefL && viaBoxL.right() - viaBoxL.left() < eolWidth) {
      bloatDistEolY = max(bloatDistEolY, eolSpace);
    }
    if (viaDefU && viaBoxU.right() - viaBoxU.left() < eolWidth) {
      bloatDistEolY = max(bloatDistEolY, eolSpace);
    }
    // eol left and right
    if (viaDefL && viaBoxL.top() - viaBoxL.bottom() < eolWidth) {
      bloatDistEolX = max(bloatDistEolX, eolSpace);
    }
    if (viaDefU && viaBoxU.top() - viaBoxU.bottom() < eolWidth) {
      bloatDistEolX = max(bloatDistEolX, eolSpace);
    }
  }

  frCoord bloatDist = max(max(bloatDistPlanar, bloatDistViaL), bloatDistViaU);
  //frCoord bloatDistSquare = bloatDist * bloatDist;

  FlexMazeIdx mIdx1;
  FlexMazeIdx mIdx2;
  // assumes width always > 2
  frBox bx(box.left()   - max(bloatDist, bloatDistEolX) - max(max(halfwidth2planar, viaBoxL.right() ), viaBoxU.right() ) + 1,
           box.bottom() - max(bloatDist, bloatDistEolY) - max(max(halfwidth2planar, viaBoxL.top()   ), viaBoxU.top()   ) + 1,
           box.right()  + max(bloatDist, bloatDistEolX) + max(max(halfwidth2planar, viaBoxL.left()  ), viaBoxU.left()  ) - 1,
           box.top()    + max(bloatDist, bloatDistEolY) + max(max(halfwidth2planar, viaBoxL.bottom()), viaBoxU.bottom()) - 1);
  gridGraph.getIdxBox(mIdx1, mIdx2, bx);
  //if (!isInitDR()) {
  //  cout <<" box " <<box <<" bloatDist " <<bloatDist <<" bx " <<bx <<endl;
  //  cout <<" midx1/2 (" <<mIdx1.x() <<", " <<mIdx1.y() <<") ("
  //                      <<mIdx2.x() <<", " <<mIdx2.y() <<") (" <<endl;
  //}

  frPoint pt;
  frBox tmpBx;
  frCoord dx, dy, prl;
  frTransform xform;
  frCoord reqDist = 0;
  frCoord distSquare = 0;
  int cnt = 0;
  for (int i = mIdx1.x(); i <= mIdx2.x(); i++) {
    for (int j = mIdx1.y(); j <= mIdx2.y(); j++) {
      gridGraph.getPoint(pt, i, j);
      xform.set(pt);
      // planar
      tmpBx.set(pt.x() - halfwidth2planar, pt.y() - halfwidth2planar,
                pt.x() + halfwidth2planar, pt.y() + halfwidth2planar);
      distSquare = box2boxDistSquare(box, tmpBx, dx, dy);
      prl = max(dx, dy);
      if (con->typeId() == frConstraintTypeEnum::frcSpacingConstraint) {
        reqDist = static_cast<frSpacingConstraint*>(con)->getMinSpacing();
      } else if (con->typeId() == frConstraintTypeEnum::frcSpacingTablePrlConstraint) {
        reqDist = static_cast<frSpacingTablePrlConstraint*>(con)->find(max(width1, width2planar), prl > 0 ? length1 : 0);
      } else if (con->typeId() == frConstraintTypeEnum::frcSpacingTableTwConstraint) {
        reqDist = static_cast<frSpacingTableTwConstraint*>(con)->find(width1, width2planar, prl > 0 ? length1 : 0);
      }
      if (distSquare < reqDist * reqDist) {
        switch(type) {
          case 0:
            gridGraph.subDRCCostPlanar(i, j, z); // safe access
            break;
          case 1:
            gridGraph.addDRCCostPlanar(i, j, z); // safe access
            break;
          case 2:
            gridGraph.subShapeCostPlanar(i, j, z);
            break;
          case 3:
            gridGraph.addShapeCostPlanar(i, j, z);
            break;
          default:
            ;
        }
        //if (isAddPathCost) {
        //  gridGraph.addDRCCostPlanar(i, j, z); // safe access
        //} else {
        //  gridGraph.subDRCCostPlanar(i, j, z); // safe access
        //}
        if (QUICKDRCTEST) {
          cout <<"    (" <<i <<", " <<j <<", " <<z <<") minSpc planer" <<endl;
        }
        cnt++;
      }
      // viaL
      if (viaDefL) {
        tmpBx.set(viaBoxL);
        tmpBx.transform(xform);
        distSquare = box2boxDistSquare(box, tmpBx, dx, dy);
        prl = max(dx, dy);
        // curr is ps
        if (isCurrPs) {
          if (dx == 0 && dy > 0) {
            prl = viaBoxL.right() - viaBoxL.left();
          } else if (dx > 0 && dy == 0) {
            prl = viaBoxL.top() - viaBoxL.bottom();
          }
        }
        if (con->typeId() == frConstraintTypeEnum::frcSpacingConstraint) {
          reqDist = static_cast<frSpacingConstraint*>(con)->getMinSpacing();
        } else if (con->typeId() == frConstraintTypeEnum::frcSpacingTablePrlConstraint) {
          reqDist = static_cast<frSpacingTablePrlConstraint*>(con)->find(max(width1, width2viaL), prl);
        } else if (con->typeId() == frConstraintTypeEnum::frcSpacingTableTwConstraint) {
          reqDist = static_cast<frSpacingTableTwConstraint*>(con)->find(width1, width2viaL, prl);
        }
        if (distSquare < reqDist * reqDist) {
          switch(type) {
            case 0:
              gridGraph.subDRCCostVia(i, j, z - 1);
              break;
            case 1:
              gridGraph.addDRCCostVia(i, j, z - 1);
              break;
            case 2:
              gridGraph.subShapeCostVia(i, j, z - 1);
              break;
            case 3:
              gridGraph.addShapeCostVia(i, j, z - 1);
              break;
            default:
              ;
          }
          //if (isAddPathCost) {
          //  gridGraph.addDRCCostVia(i, j, z - 1);
          //} else {
          //  gridGraph.subDRCCostVia(i, j, z - 1);
          //}
          if (QUICKDRCTEST) {
            cout <<"    (" <<i <<", " <<j <<", " <<z - 1 <<") U minSpc via" <<endl;
          }
        } else {
          //modMinSpacingCostVia_eol(box, tmpBx, isAddPathCost, false, i, j, z);
          modMinSpacingCostVia_eol(box, tmpBx, type, false, i, j, z);
        }
        //modMinSpacingCostVia_eol(box, tmpBx, isAddPathCost, false, i, j, z);
      }
      if (viaDefU) {
        tmpBx.set(viaBoxU);
        tmpBx.transform(xform);
        distSquare = box2boxDistSquare(box, tmpBx, dx, dy);
        prl = max(dx, dy);
        // curr is ps
        if (isCurrPs) {
          if (dx == 0 && dy > 0) {
            prl = viaBoxU.right() - viaBoxU.left();
          } else if (dx > 0 && dy == 0) {
            prl = viaBoxU.top() - viaBoxU.bottom();
          }
        }
        if (con->typeId() == frConstraintTypeEnum::frcSpacingConstraint) {
          reqDist = static_cast<frSpacingConstraint*>(con)->getMinSpacing();
        } else if (con->typeId() == frConstraintTypeEnum::frcSpacingTablePrlConstraint) {
          reqDist = static_cast<frSpacingTablePrlConstraint*>(con)->find(max(width1, width2viaU), prl);
        } else if (con->typeId() == frConstraintTypeEnum::frcSpacingTableTwConstraint) {
          reqDist = static_cast<frSpacingTableTwConstraint*>(con)->find(width1, width2viaU, prl);
        }
        if (distSquare < reqDist * reqDist) {
          switch(type) {
            case 0:
              gridGraph.subDRCCostVia(i, j, z);
              break;
            case 1:
              gridGraph.addDRCCostVia(i, j, z);
              break;
            case 2:
              gridGraph.subShapeCostVia(i, j, z); // safe access
              break;
            case 3:
              gridGraph.addShapeCostVia(i, j, z); // safe access
              break;
            default:
              ;
          }
          //if (isAddPathCost) {
          //  gridGraph.addDRCCostVia(i, j, z);
          //} else {
          //  gridGraph.subDRCCostVia(i, j, z);
          //}
          if (QUICKDRCTEST) {
            cout <<"    (" <<i <<", " <<j <<", " <<z <<") U minSpc via" <<endl;
          }
        } else {
          //modMinSpacingCostVia_eol(box, tmpBx, isAddPathCost, true, i, j, z);
          modMinSpacingCostVia_eol(box, tmpBx, type, true, i, j, z);
        }
        //modMinSpacingCostVia_eol(box, tmpBx, isAddPathCost, true, i, j, z);
      }
    }
  }
  //cout <<"planer mod " <<cnt <<" edges" <<endl;
}

/*inline*/ void FlexDRWorker::modMinSpacingCostVia_eol_helper(const frBox &box, const frBox &testBox, int type, bool isUpperVia,
                                                          frMIdx i, frMIdx j, frMIdx z) {
  if (testBox.overlaps(box, false)) {
    if (isUpperVia) {
      switch(type) {
        case 0:
          gridGraph.subDRCCostVia(i, j, z);
          break;
        case 1:
          gridGraph.addDRCCostVia(i, j, z);
          break;
        case 2:
          gridGraph.subShapeCostVia(i, j, z); // safe access
          break;
        case 3:
          gridGraph.addShapeCostVia(i, j, z); // safe access
          break;
        default:
          ;
      }
      //if (isAddPathCost) {
      //  gridGraph.addDRCCostVia(i, j, z);
      //} else {
      //  gridGraph.subDRCCostVia(i, j, z);
      //}
      if (QUICKDRCTEST) {
        cout <<"    (" <<i <<", " <<j <<", " <<z <<") U minSpc eol helper" <<endl;
      }
    } else {
      switch(type) {
        case 0:
          gridGraph.subDRCCostVia(i, j, z - 1);
          break;
        case 1:
          gridGraph.addDRCCostVia(i, j, z - 1);
          break;
        case 2:
          gridGraph.subShapeCostVia(i, j, z - 1); // safe access
          break;
        case 3:
          gridGraph.addShapeCostVia(i, j, z - 1); // safe access
          break;
        default:
          ;
      }
      //if (isAddPathCost) {
      //  gridGraph.addDRCCostVia(i, j, z - 1);
      //} else {
      //  gridGraph.subDRCCostVia(i, j, z - 1);
      //}
      if (QUICKDRCTEST) {
        cout <<"    (" <<i <<", " <<j <<", " <<z - 1 <<") U minSpc eol helper" <<endl;
      }
    }
  }
}

/*inline*/ void FlexDRWorker::modMinSpacingCostVia_eol(const frBox &box, const frBox &tmpBx, int type, bool isUpperVia,
                                                   frMIdx i, frMIdx j, frMIdx z) {
  auto lNum = gridGraph.getLayerNum(z);
  frBox testBox;
  if (getDesign()->getTech()->getLayer(lNum)->hasEolSpacing()) {
    for (auto eolCon: getDesign()->getTech()->getLayer(lNum)->getEolSpacing()) {
      auto eolSpace  = eolCon->getMinSpacing();
      auto eolWidth  = eolCon->getEolWidth();
      auto eolWithin = eolCon->getEolWithin();
      // eol to up and down
      if (tmpBx.right() - tmpBx.left() < eolWidth) {
        testBox.set(tmpBx.left() - eolWithin, tmpBx.top(),               tmpBx.right() + eolWithin, tmpBx.top() + eolSpace);
        //modMinSpacingCostVia_eol_helper(box, testBox, isAddPathCost, isUpperVia, i, j, z);
        modMinSpacingCostVia_eol_helper(box, testBox, type, isUpperVia, i, j, z);

        testBox.set(tmpBx.left() - eolWithin, tmpBx.bottom() - eolSpace, tmpBx.right() + eolWithin, tmpBx.bottom());
        //modMinSpacingCostVia_eol_helper(box, testBox, isAddPathCost, isUpperVia, i, j, z);
        modMinSpacingCostVia_eol_helper(box, testBox, type, isUpperVia, i, j, z);
      }
      // eol to left and right
      if (tmpBx.top() - tmpBx.bottom() < eolWidth) {
        testBox.set(tmpBx.right(),           tmpBx.bottom() - eolWithin, tmpBx.right() + eolSpace, tmpBx.top() + eolWithin);
        //modMinSpacingCostVia_eol_helper(box, testBox, isAddPathCost, isUpperVia, i, j, z);
        modMinSpacingCostVia_eol_helper(box, testBox, type, isUpperVia, i, j, z);

        testBox.set(tmpBx.left() - eolSpace, tmpBx.bottom() - eolWithin, tmpBx.left(),             tmpBx.top() + eolWithin);
        //modMinSpacingCostVia_eol_helper(box, testBox, isAddPathCost, isUpperVia, i, j, z);
        modMinSpacingCostVia_eol_helper(box, testBox, type, isUpperVia, i, j, z);
      }
    }
  }
}

void FlexDRWorker::modMinimumcutCostVia(const frBox &box, frMIdx z, int type, bool isUpperVia) {
  auto lNum = gridGraph.getLayerNum(z);
  // obj1 = curr obj
  frCoord width1  = box.width();
  frCoord length1 = box.length();
  // obj2 = other obj
  // default via dimension
  frViaDef* viaDef = nullptr;
  if (isUpperVia) {
    viaDef = (lNum < getDesign()->getTech()->getTopLayerNum()) ?
             getDesign()->getTech()->getLayer(lNum+1)->getDefaultViaDef() :
             nullptr;
  } else {
    viaDef = (lNum > getDesign()->getTech()->getBottomLayerNum()) ?
             getDesign()->getTech()->getLayer(lNum-1)->getDefaultViaDef() :
             nullptr;
  }
  if (viaDef == nullptr) {
    return;
  }
  frVia via(viaDef);
  frBox viaBox(0,0,0,0);
  if (isUpperVia) {
    via.getCutBBox(viaBox);
  } else {
    via.getCutBBox(viaBox);
  }

  FlexMazeIdx mIdx1, mIdx2;
  frBox bx, tmpBx, sViaBox;
  frTransform xform;
  frPoint pt;
  frCoord dx ,dy;
  frVia sVia;
  for (auto &con: getDesign()->getTech()->getLayer(lNum)->getMinimumcutConstraints()) {
    // check via2cut to box
    // check whether via can be placed on the pin
    //if (!con->hasLength() && width1 > con->getWidth()) {
    if ((!con->hasLength() || (con->hasLength() && length1 > con->getLength())) && width1 > con->getWidth()) {
      bool checkVia2 = false;
      if (!con->hasConnection()) {
        checkVia2 = true;
      } else {
        if (con->getConnection() == frMinimumcutConnectionEnum::FROMABOVE && isUpperVia) {
          checkVia2 = true;
        } else if (con->getConnection() == frMinimumcutConnectionEnum::FROMBELOW && !isUpperVia) {
          checkVia2 = true;
        }
      }
      if (!checkVia2) {
        continue;
      }
      // block via on pin
      frCoord dist = 0;
      if (con->hasLength()) {
        dist = con->getDistance();
        // conservative for macro pin
        // TODO: revert the += to be more accurate and check qor change
        dist += getDesign()->getTech()->getLayer(lNum)->getPitch();
      }
      // assumes width always > 2
      bx.set(box.left()   - dist - (viaBox.right() - 0) + 1,
             box.bottom() - dist - (viaBox.top() - 0) + 1,
             box.right()  + dist + (0 - viaBox.left())  - 1,
             box.top()    + dist + (0 - viaBox.bottom()) - 1);
      gridGraph.getIdxBox(mIdx1, mIdx2, bx);

      for (int i = mIdx1.x(); i <= mIdx2.x(); i++) {
        for (int j = mIdx1.y(); j <= mIdx2.y(); j++) {
          gridGraph.getPoint(pt, i, j);
          xform.set(pt);
          tmpBx.set(viaBox);
          if (gridGraph.isSVia(i, j, isUpperVia ? z : z - 1)) {
            //auto sViaDef= apSVia[FlexMazeIdx(i, j, isUpperVia ? z : z - 1)];
            auto sViaDef = apSVia[FlexMazeIdx(i, j, isUpperVia ? z : z - 1)]->getAccessViaDef();
            sVia.setViaDef(sViaDef);
            if (isUpperVia) {
              sVia.getCutBBox(sViaBox);
            } else {
              sVia.getCutBBox(sViaBox);
            }
            tmpBx.set(sViaBox);
            //continue;
          }
          tmpBx.transform(xform);
          box2boxDistSquareNew(box, tmpBx, dx, dy);
          //prl = max(-dx, -dy);
          if (!con->hasLength()) {
            if (dx <= 0 && dy <= 0) {
              ;
            } else {
              continue;
            }
          } else {
            if (dx > 0 && dy > 0 && dx + dy < dist) {
              ;
            } else {
              continue;
            }
          }
          if (isUpperVia) {
            switch(type) {
              case 0:
                gridGraph.subDRCCostVia(i, j, z); // safe access
                break;
              case 1:
                gridGraph.addDRCCostVia(i, j, z); // safe access
                break;
              case 2:
                gridGraph.subShapeCostVia(i, j, z); // safe access
                break;
              case 3:
                gridGraph.addShapeCostVia(i, j, z); // safe access
                break;
              default:
                ;
            }
            if (QUICKDRCTEST) {
              cout <<"    (" <<i <<", " <<j <<", " <<z <<") U minSpc via" <<endl;
            }
          } else {
            switch(type) {
              case 0:
                gridGraph.subDRCCostVia(i, j, z - 1); // safe access
                break;
              case 1:
                gridGraph.addDRCCostVia(i, j, z - 1); // safe access
                break;
              case 2:
                gridGraph.subShapeCostVia(i, j, z - 1); // safe access
                break;
              case 3:
                gridGraph.addShapeCostVia(i, j, z - 1); // safe access
                break;
              default:
                ;
            }
            if (QUICKDRCTEST) {
              cout <<"    (" <<i <<", " <<j <<", " <<z - 1 <<") U minSpc via" <<endl;
            }
          }
        }
      }

    }
    //// has length, check via out of pin
    //if (con->hasLength() && length1 > con->getLength() && width1 > con->getWidth()) {
    //  bool checkVia2 = false;
    //  if (!con->hasConnection()) {
    //    checkVia2 = true;
    //  } else {
    //    if (con->getConnection() == frMinimumcutConnectionEnum::FROMABOVE && isVia2Above) {
    //      checkVia2 = true;
    //    } else if (con->getConnection() == frMinimumcutConnectionEnum::FROMBELOW && !isVia2Above) {
    //      checkVia2 = true;
    //    }
    //  }
    //  if (!checkVia2) {
    //    continue;
    //  }
    //  // block via outside of pin
    //  frCoord dist = con->getDistance();
    //  // assumes width always > 2
    //  bx.set(box.left()   - dist - (viaBox.right() - 0) + 1,
    //         box.bottom() - dist - (viaBox.top() - 0) + 1,
    //         box.right()  + dist + (0 - viaBox.left())  - 1,
    //         box.top()    + dist + (0 - viaBox.bottom()) - 1);
    //  gridGraph.getIdxBox(mIdx1, mIdx2, bx);
    //}
  }
}

void FlexDRWorker::modMinSpacingCostVia(const frBox &box, frMIdx z, int type, bool isUpperVia, bool isCurrPs, bool isBlockage) {
  auto lNum = gridGraph.getLayerNum(z);
  // obj1 = curr obj
  frCoord width1  = box.width();
  frCoord length1 = box.length();
  // obj2 = other obj
  // default via dimension
  frViaDef* viaDef = nullptr;
  if (isUpperVia) {
    viaDef = (lNum < getDesign()->getTech()->getTopLayerNum()) ?
             getDesign()->getTech()->getLayer(lNum+1)->getDefaultViaDef() :
             nullptr;
  } else {
    viaDef = (lNum > getDesign()->getTech()->getBottomLayerNum()) ?
             getDesign()->getTech()->getLayer(lNum-1)->getDefaultViaDef() :
             nullptr;
  }
  if (viaDef == nullptr) {
    return;
  }
  frVia via(viaDef);
  frBox viaBox(0,0,0,0);
  if (isUpperVia) {
    via.getLayer1BBox(viaBox);
  } else {
    via.getLayer2BBox(viaBox);
  }
  frCoord width2  = viaBox.width();
  frCoord length2 = viaBox.length();

  // via prl should check min area patch metal if not fat via
  frCoord defaultWidth = getDesign()->getTech()->getLayer(lNum)->getWidth();
  bool isH = (getDesign()->getTech()->getLayer(lNum)->getDir() == frPrefRoutingDirEnum::frcHorzPrefRoutingDir);
  bool isFatVia = (isH) ?
                  (viaBox.top() - viaBox.bottom() > defaultWidth) :
                  (viaBox.right() - viaBox.left() > defaultWidth);

  frCoord length2_mar = length2;
  frCoord patchLength = 0;
  if (!isFatVia) {
    auto minAreaConstraint = getDesign()->getTech()->getLayer(lNum)->getAreaConstraint();
    auto minArea           = minAreaConstraint ? minAreaConstraint->getMinArea() : 0;
    patchLength            = frCoord(ceil(1.0 * minArea / defaultWidth / getDesign()->getTech()->getManufacturingGrid())) *
                             frCoord(getDesign()->getTech()->getManufacturingGrid());
    length2_mar = max(length2_mar, patchLength);
  }

  // spacing value needed
  frCoord bloatDist = 0;
  auto con = getDesign()->getTech()->getLayer(lNum)->getMinSpacing();
  if (con) {
    if (con->typeId() == frConstraintTypeEnum::frcSpacingConstraint) {
      bloatDist = static_cast<frSpacingConstraint*>(con)->getMinSpacing();
    } else if (con->typeId() == frConstraintTypeEnum::frcSpacingTablePrlConstraint) {
      bloatDist = (isBlockage && getTech()->useMinSpacingForObstructions() && !isFatVia) ? static_cast<frSpacingTablePrlConstraint*>(con)->findMin() :
                               static_cast<frSpacingTablePrlConstraint*>(con)->find(max(width1, width2), isCurrPs ?
                                                                                                         (length2_mar) :
                                                                                                         min(length1, length2_mar));
    } else if (con->typeId() == frConstraintTypeEnum::frcSpacingTableTwConstraint) {
      bloatDist = (isBlockage && getTech()->useMinSpacingForObstructions() && !isFatVia) ? static_cast<frSpacingTableTwConstraint*>(con)->findMin() :
                               static_cast<frSpacingTableTwConstraint*>(con)->find(width1, width2, isCurrPs ?
                                                                                                   (length2_mar) :
                                                                                                   min(length1, length2_mar));
    } else {
      cout <<"Warning: min spacing rule not supporterd" <<endl;
      return;
    }
  } else {
    cout <<"Warning: no min spacing rule" <<endl;
    return;
  }
  // if (isBlockage && (!getTech()->useMinSpacingForObstructions())) {
  //   bloatDist = 0;
  // }
  // other obj eol spc to curr obj
  // no need to blaot eolWithin because eolWithin always < minSpacing
  frCoord bloatDistEolX = 0;
  frCoord bloatDistEolY = 0;
  for (auto con: getDesign()->getTech()->getLayer(lNum)->getEolSpacing()) {
    auto eolSpace  = con->getMinSpacing();
    auto eolWidth  = con->getEolWidth();
    // eol up and down
    if (viaBox.right() - viaBox.left() < eolWidth) {
      bloatDistEolY = max(bloatDistEolY, eolSpace);
    }
    // eol left and right
    if (viaBox.top() - viaBox.bottom() < eolWidth) {
      bloatDistEolX = max(bloatDistEolX, eolSpace);
    }
  }
  //frCoord bloatDistSquare = bloatDist * bloatDist;

  FlexMazeIdx mIdx1;
  FlexMazeIdx mIdx2;
  // assumes width always > 2
  frBox bx(box.left()   - max(bloatDist, bloatDistEolX) - (viaBox.right() - 0) + 1,
             box.bottom() - max(bloatDist, bloatDistEolY) - (viaBox.top() - 0) + 1,
           box.right()  + max(bloatDist, bloatDistEolX) + (0 - viaBox.left())  - 1,
             box.top()    + max(bloatDist, bloatDistEolY) + (0 - viaBox.bottom()) - 1);
  gridGraph.getIdxBox(mIdx1, mIdx2, bx);

  frPoint pt;
  frBox tmpBx;
  frCoord distSquare = 0;
  frCoord dx, dy, prl;
  frTransform xform;
  frCoord reqDist = 0;
  frBox sViaBox;
  frVia sVia;
  for (int i = mIdx1.x(); i <= mIdx2.x(); i++) {
    for (int j = mIdx1.y(); j <= mIdx2.y(); j++) {
      gridGraph.getPoint(pt, i, j);
      xform.set(pt);
      tmpBx.set(viaBox);
      if (gridGraph.isSVia(i, j, isUpperVia ? z : z - 1)) {
        //auto sViaDef= apSVia[FlexMazeIdx(i, j, isUpperVia ? z : z - 1)];
        auto sViaDef = apSVia[FlexMazeIdx(i, j, isUpperVia ? z : z - 1)]->getAccessViaDef();
        sVia.setViaDef(sViaDef);
        if (isUpperVia) {
          sVia.getLayer1BBox(sViaBox);
        } else {
          sVia.getLayer2BBox(sViaBox);
        }
        tmpBx.set(sViaBox);
        //continue;
      }
      tmpBx.transform(xform);
      distSquare = box2boxDistSquareNew(box, tmpBx, dx, dy);
      prl = max(-dx, -dy);
      // curr is ps
      if (isCurrPs) {
        if (-dy >= 0 && prl == -dy) {
          prl = viaBox.top() - viaBox.bottom();
          // ignore svia effect here...
          if (!isH && !isFatVia) {
            prl = max(prl, patchLength);
          }
        } else if (-dx >= 0 && prl == -dx) {
          prl = viaBox.right() - viaBox.left();
          if (isH && !isFatVia) {
            prl = max(prl, patchLength);
          }
        }
      } else {
        ;
      }
      if (con->typeId() == frConstraintTypeEnum::frcSpacingConstraint) {
        reqDist = static_cast<frSpacingConstraint*>(con)->getMinSpacing();
      } else if (con->typeId() == frConstraintTypeEnum::frcSpacingTablePrlConstraint) {
        reqDist = (isBlockage && getTech()->useMinSpacingForObstructions() && !isFatVia) ? static_cast<frSpacingTablePrlConstraint*>(con)->findMin() :
                               static_cast<frSpacingTablePrlConstraint*>(con)->find(max(width1, width2), prl);
      } else if (con->typeId() == frConstraintTypeEnum::frcSpacingTableTwConstraint) {
        reqDist = (isBlockage && getTech()->useMinSpacingForObstructions() && !isFatVia) ? static_cast<frSpacingTableTwConstraint*>(con)->findMin() :
                               static_cast<frSpacingTableTwConstraint*>(con)->find(width1, width2, prl);
      }
      // if (isBlockage && (!getTech()->useMinSpacingForObstructions())) {
      //   reqDist = 0;
      // }
      if (distSquare < reqDist * reqDist) {
        if (isUpperVia) {
          switch(type) {
            case 0:
              gridGraph.subDRCCostVia(i, j, z); // safe access
              break;
            case 1:
              gridGraph.addDRCCostVia(i, j, z); // safe access
              break;
            case 2:
              gridGraph.subShapeCostVia(i, j, z); // safe access
              break;
            case 3:
              gridGraph.addShapeCostVia(i, j, z); // safe access
              break;
            default:
              ;
          }
          //if (isAddPathCost) {
          //  gridGraph.addDRCCostVia(i, j, z);
          //} else {
          //  gridGraph.subDRCCostVia(i, j, z);
          //}
          if (QUICKDRCTEST) {
            cout <<"    (" <<i <<", " <<j <<", " <<z <<") U minSpc via" <<endl;
          }
        } else {
          switch(type) {
            case 0:
              gridGraph.subDRCCostVia(i, j, z - 1); // safe access
              break;
            case 1:
              gridGraph.addDRCCostVia(i, j, z - 1); // safe access
              break;
            case 2:
              gridGraph.subShapeCostVia(i, j, z - 1); // safe access
              break;
            case 3:
              gridGraph.addShapeCostVia(i, j, z - 1); // safe access
              break;
            default:
              ;
          }
          //if (isAddPathCost) {
          //  gridGraph.addDRCCostVia(i, j, z - 1);
          //} else {
          //  gridGraph.subDRCCostVia(i, j, z - 1);
          //}
          if (QUICKDRCTEST) {
            cout <<"    (" <<i <<", " <<j <<", " <<z - 1 <<") U minSpc via" <<endl;
          }
        }
      }
      // eol, other obj to curr obj
      //modMinSpacingCostVia_eol(box, tmpBx, isAddPathCost, isUpperVia, i, j, z);
      modMinSpacingCostVia_eol(box, tmpBx, type, isUpperVia, i, j, z);
    }
  }

}

// eolType == 0: planer
// eolType == 1: down
// eolType == 2: up
/*inline*/ void FlexDRWorker::modEolSpacingCost_helper(const frBox &testbox, frMIdx z, int type, int eolType) {
  auto lNum = gridGraph.getLayerNum(z);
  frBox bx;
  if (eolType == 0) {
    // layer default width
    frCoord width2     = getDesign()->getTech()->getLayer(lNum)->getWidth();
    frCoord halfwidth2 = width2 / 2;
    // assumes width always > 2
    bx.set(testbox.left()   - halfwidth2 + 1, testbox.bottom() - halfwidth2 + 1,
           testbox.right()  + halfwidth2 - 1, testbox.top()    + halfwidth2 - 1);
  } else {
    // default via dimension
    frViaDef* viaDef = nullptr;
    if (eolType == 1) {
      viaDef = (lNum > getDesign()->getTech()->getBottomLayerNum()) ?
               getDesign()->getTech()->getLayer(lNum-1)->getDefaultViaDef() :
               nullptr;
    } else if (eolType == 2) {
      viaDef = (lNum < getDesign()->getTech()->getTopLayerNum()) ?
               getDesign()->getTech()->getLayer(lNum+1)->getDefaultViaDef() :
               nullptr;
    }
    if (viaDef == nullptr) {
      return;
    }
    frVia via(viaDef);
    frBox viaBox(0,0,0,0);
    if (eolType == 2) { // upper via
      via.getLayer1BBox(viaBox);
    } else {
      via.getLayer2BBox(viaBox);
    }
    // assumes via bbox always > 2
    bx.set(testbox.left()  - (viaBox.right() - 0) + 1, testbox.bottom() - (viaBox.top() - 0) + 1,
           testbox.right() + (0 - viaBox.left())  - 1, testbox.top()    + (0 - viaBox.bottom()) - 1);
  }

  FlexMazeIdx mIdx1;
  FlexMazeIdx mIdx2;
  gridGraph.getIdxBox(mIdx1, mIdx2, bx); // >= bx

  frVia sVia;
  frBox sViaBox;
  frTransform xform;
  frPoint pt;

  for (int i = mIdx1.x(); i <= mIdx2.x(); i++) {
    for (int j = mIdx1.y(); j <= mIdx2.y(); j++) {
      if (eolType == 0) {
        switch(type) {
          case 0:
            gridGraph.subDRCCostPlanar(i, j, z); // safe access
            break;
          case 1:
            gridGraph.addDRCCostPlanar(i, j, z); // safe access
            break;
          case 2:
            gridGraph.subShapeCostPlanar(i, j, z); // safe access
            break;
          case 3:
            gridGraph.addShapeCostPlanar(i, j, z); // safe access
            break;
          default:
            ;
        }
        //if (isAddPathCost) {
        //  gridGraph.addDRCCostPlanar(i, j, z); // safe access
        //} else {
        //  gridGraph.subDRCCostPlanar(i, j, z); // safe access
        //}
        if (QUICKDRCTEST) {
          cout <<"    (" <<i <<", " <<j <<", " <<z <<") N eolSpc" <<endl;
        }
      } else if (eolType == 1) {
        if (gridGraph.isSVia(i, j, z - 1)) {
          gridGraph.getPoint(pt, i, j);
          auto sViaDef = apSVia[FlexMazeIdx(i, j, z - 1)]->getAccessViaDef();
          sVia.setViaDef(sViaDef);
          sVia.setOrigin(pt);
          sVia.getLayer2BBox(sViaBox);
          if (!sViaBox.overlaps(testbox, false)) {
            continue;
          }
        }
        switch(type) {
          case 0:
            gridGraph.subDRCCostVia(i, j, z - 1); // safe access
            break;
          case 1:
            gridGraph.addDRCCostVia(i, j, z - 1); // safe access
            break;
          case 2:
            gridGraph.subShapeCostVia(i, j, z - 1); // safe access
            break;
          case 3:
            gridGraph.addShapeCostVia(i, j, z - 1); // safe access
            break;
          default:
            ;
        }
        //if (isAddPathCost) {
        //  gridGraph.addDRCCostVia(i, j, z - 1); // safe access
        //} else {
        //  gridGraph.subDRCCostVia(i, j, z - 1); // safe access
        //}
        if (QUICKDRCTEST) {
          cout <<"    (" <<i <<", " <<j <<", " <<z - 1 <<") U eolSpc" <<endl;
        }
      } else if (eolType == 2) {
        if (gridGraph.isSVia(i, j, z)) {
          gridGraph.getPoint(pt, i, j);
          auto sViaDef = apSVia[FlexMazeIdx(i, j, z)]->getAccessViaDef();
          sVia.setViaDef(sViaDef);
          sVia.setOrigin(pt);
          sVia.getLayer1BBox(sViaBox);
          if (!sViaBox.overlaps(testbox, false)) {
            continue;
          }
        }
        switch(type) {
          case 0:
            gridGraph.subDRCCostVia(i, j, z); // safe access
            break;
          case 1:
            gridGraph.addDRCCostVia(i, j, z); // safe access
            break;
          case 2:
            gridGraph.subShapeCostVia(i, j, z); // safe access
            break;
          case 3:
            gridGraph.addShapeCostVia(i, j, z); // safe access
            break;
          default:
            ;
        }
        //if (isAddPathCost) {
        //  gridGraph.addDRCCostVia(i, j, z); // safe access
        //} else {
        //  gridGraph.subDRCCostVia(i, j, z); // safe access
        //}
        if (QUICKDRCTEST) {
          cout <<"    (" <<i <<", " <<j <<", " <<z <<") U eolSpc" <<endl;
        }
      }
    }
  }
}

/*inline*/ void FlexDRWorker::modEolSpacingCost(const frBox &box, frMIdx z, int type, bool isSkipVia) {
  auto lNum = gridGraph.getLayerNum(z);
  frBox testBox;
  if (getDesign()->getTech()->getLayer(lNum)->hasEolSpacing()) {
    for (auto con: getDesign()->getTech()->getLayer(lNum)->getEolSpacing()) {
      auto eolSpace  = con->getMinSpacing();
      auto eolWidth  = con->getEolWidth();
      auto eolWithin = con->getEolWithin();
      // curr obj to other obj eol
      //if (!isInitDR()) {
      //  cout <<"eolSpace/within = " <<eolSpace <<" " <<eolWithin <<endl;
      //}
      // eol to up and down
      if (box.right() - box.left() < eolWidth) {
        testBox.set(box.left() - eolWithin, box.top(),               box.right() + eolWithin, box.top() + eolSpace);
        //if (!isInitDR()) {
        //  cout <<"  topBox " <<testBox <<endl;
        //}
        //modEolSpacingCost_helper(testBox, z, isAddPathCost, 0);
        //modEolSpacingCost_helper(testBox, z, isAddPathCost, 1);
        //modEolSpacingCost_helper(testBox, z, isAddPathCost, 2);
        modEolSpacingCost_helper(testBox, z, type, 0);
        if (!isSkipVia) {
          modEolSpacingCost_helper(testBox, z, type, 1);
          modEolSpacingCost_helper(testBox, z, type, 2);
        }
        testBox.set(box.left() - eolWithin, box.bottom() - eolSpace, box.right() + eolWithin, box.bottom());
        //if (!isInitDR()) {
        //  cout <<"  bottomBox " <<testBox <<endl;
        //}
        //modEolSpacingCost_helper(testBox, z, isAddPathCost, 0);
        //modEolSpacingCost_helper(testBox, z, isAddPathCost, 1);
        //modEolSpacingCost_helper(testBox, z, isAddPathCost, 2);
        modEolSpacingCost_helper(testBox, z, type, 0);
        if (!isSkipVia) {
          modEolSpacingCost_helper(testBox, z, type, 1);
          modEolSpacingCost_helper(testBox, z, type, 2);
        }
      }
      // eol to left and right
      if (box.top() - box.bottom() < eolWidth) {
        testBox.set(box.right(),           box.bottom() - eolWithin, box.right() + eolSpace, box.top() + eolWithin);
        //if (!isInitDR()) {
        //  cout <<"  rightBox " <<testBox <<endl;
        //}
        //modEolSpacingCost_helper(testBox, z, isAddPathCost, 0);
        //modEolSpacingCost_helper(testBox, z, isAddPathCost, 1);
        //modEolSpacingCost_helper(testBox, z, isAddPathCost, 2);
        modEolSpacingCost_helper(testBox, z, type, 0);
        if (!isSkipVia) {
          modEolSpacingCost_helper(testBox, z, type, 1);
          modEolSpacingCost_helper(testBox, z, type, 2);
        }
        testBox.set(box.left() - eolSpace, box.bottom() - eolWithin, box.left(),             box.top() + eolWithin);
        //if (!isInitDR()) {
        //  cout <<"  leftBox " <<testBox <<endl;
        //}
        //modEolSpacingCost_helper(testBox, z, isAddPathCost, 0);
        //modEolSpacingCost_helper(testBox, z, isAddPathCost, 1);
        //modEolSpacingCost_helper(testBox, z, isAddPathCost, 2);
        modEolSpacingCost_helper(testBox, z, type, 0);
        if (!isSkipVia) {
          modEolSpacingCost_helper(testBox, z, type, 1);
          modEolSpacingCost_helper(testBox, z, type, 2);
        }
      }
      // other obj to curr obj eol
    }
  }
}

// forbid via if it would trigger violation
void FlexDRWorker::modAdjCutSpacingCost_fixedObj(const frBox &origCutBox, frVia *origVia) {
  if (origVia->getNet()->getType() != frNetEnum::frcPowerNet && origVia->getNet()->getType() != frNetEnum::frcGroundNet) {
    return;
  }
  auto lNum = origVia->getViaDef()->getCutLayerNum();
  for (auto con: getDesign()->getTech()->getLayer(lNum)->getCutSpacing()) {
    if (con->getAdjacentCuts() == -1) {
      continue;
    }
    bool hasFixedViol = false;

    gtl::point_data<frCoord> origCenter((origCutBox.left() + origCutBox.right()) / 2, (origCutBox.bottom() + origCutBox.top()) / 2);
    gtl::rectangle_data<frCoord> origCutRect(origCutBox.left(), origCutBox.bottom(), origCutBox.right(), origCutBox.top());

    frBox viaBox;
    origVia->getCutBBox(viaBox);

    auto reqDistSquare = con->getCutSpacing();
    reqDistSquare *= reqDistSquare;

    auto cutWithin = con->getCutWithin();
    frBox queryBox;
    viaBox.bloat(cutWithin, queryBox);

    vector<rq_rptr_value_t<frBlockObject> > result;
    getRegionQuery()->query(queryBox, lNum, result);

    frBox box;
    for (auto &[boostb, obj]:result) {
      box.set(boostb.min_corner().x(), boostb.min_corner().y(), boostb.max_corner().x(), boostb.max_corner().y());
      if (obj->typeId() == frcVia) {
        auto via = static_cast<frVia*>(obj);
        if (via->getNet()->getType() != frNetEnum::frcPowerNet && via->getNet()->getType() != frNetEnum::frcGroundNet) {
          continue;
        }
        if (origCutBox == box) {
          continue;
        }

        gtl::rectangle_data<frCoord> cutRect(box.left(), box.bottom(), box.right(), box.top());
        gtl::point_data<frCoord> cutCenterPt((box.left() + box.right()) / 2, (box.bottom() + box.top()) / 2);

        frCoord distSquare = 0;
        if (con->hasCenterToCenter()) {
          distSquare = gtl::distance_squared(origCenter, cutCenterPt);
        } else {
          distSquare = gtl::square_euclidean_distance(origCutRect, cutRect);
        }

        if (distSquare < reqDistSquare) {
          hasFixedViol = true;
          break;
        }
      }
    }

    // block adjacent via idx if will trigger violation
    // pessimistic since block a box
    if (hasFixedViol) {
      FlexMazeIdx mIdx1, mIdx2;
      frBox spacingBox;
      auto reqDist = con->getCutSpacing();
      auto cutWidth = getDesign()->getTech()->getLayer(lNum)->getWidth();
      if (con->hasCenterToCenter()) {
        spacingBox.set(origCenter.x() - reqDist, origCenter.y() - reqDist, origCenter.x() + reqDist, origCenter.y() + reqDist);
      } else {
        origCutBox.bloat(reqDist + cutWidth / 2, spacingBox);
      }
      // cout << "  @@@ debug: blocking for adj (" << spacingBox.left() / 2000.0 << ", " << spacingBox.bottom() / 2000.0
      //      << ") -- (" << spacingBox.right() / 2000.0 << ", " << spacingBox.top() / 2000.0 << ")\n";
      gridGraph.getIdxBox(mIdx1, mIdx2, spacingBox);

      frMIdx zIdx = gridGraph.getMazeZIdx(origVia->getViaDef()->getLayer1Num());
      for (int i = mIdx1.x(); i <= mIdx2.x(); i++) {
        for (int j = mIdx1.y(); j <= mIdx2.y(); j++) {
          gridGraph.setBlocked(i, j, zIdx, frDirEnum::U);
        }
      }
    }

  }
}

/*inline*/ void FlexDRWorker::modCutSpacingCost(const frBox &box, frMIdx z, int type, bool isBlockage) {
  auto lNum = gridGraph.getLayerNum(z) + 1;
  if (!getDesign()->getTech()->getLayer(lNum)->hasCutSpacing()) {
    return;
  }
  // obj1 = curr obj
  // obj2 = other obj
  // default via dimension
  frViaDef* viaDef = getDesign()->getTech()->getLayer(lNum)->getDefaultViaDef();
  frVia via(viaDef);
  frBox viaBox(0,0,0,0);
  via.getCutBBox(viaBox);

  // spacing value needed
  frCoord bloatDist = 0;
  for (auto con: getDesign()->getTech()->getLayer(lNum)->getCutSpacing()) {
    bloatDist = max(bloatDist, con->getCutSpacing());
    if (con->getAdjacentCuts() != -1 && isBlockage) {
      bloatDist = max(bloatDist, con->getCutWithin());
    }
  }
  //frCoord bloatDistSquare = bloatDist * bloatDist;

  FlexMazeIdx mIdx1;
  FlexMazeIdx mIdx2;
  // assumes width always > 2
  frBox bx(box.left()   - bloatDist - (viaBox.right() - 0) + 1,
           box.bottom() - bloatDist - (viaBox.top() - 0) + 1,
           box.right()  + bloatDist + (0 - viaBox.left())  - 1,
           box.top()    + bloatDist + (0 - viaBox.bottom()) - 1);
  gridGraph.getIdxBox(mIdx1, mIdx2, bx);

  frPoint pt;
  frBox tmpBx;
  frCoord distSquare = 0;
  frCoord c2cSquare = 0;
  frCoord dx, dy, prl;
  frTransform xform;
  //frCoord reqDist = 0;
  frCoord reqDistSquare = 0;
  frPoint boxCenter, tmpBxCenter;
  boxCenter.set((box.left() + box.right()) / 2, (box.bottom() + box.top()) / 2);
  frCoord currDistSquare = 0;
  bool hasViol = false;
  for (int i = mIdx1.x(); i <= mIdx2.x(); i++) {
    for (int j = mIdx1.y(); j <= mIdx2.y(); j++) {
      for (auto &uFig: via.getViaDef()->getCutFigs()) {
        auto obj = static_cast<frRect*>(uFig.get());
        gridGraph.getPoint(pt, i, j);
        xform.set(pt);
        obj->getBBox(tmpBx);
        //tmpBx.set(viaBox);
        tmpBx.transform(xform);
        tmpBxCenter.set((tmpBx.left() + tmpBx.right()) / 2, (tmpBx.bottom() + tmpBx.top()) / 2);
        distSquare = box2boxDistSquareNew(box, tmpBx, dx, dy);
        c2cSquare = (boxCenter.x() - tmpBxCenter.x()) * (boxCenter.x() - tmpBxCenter.x()) +
                    (boxCenter.y() - tmpBxCenter.y()) * (boxCenter.y() - tmpBxCenter.y());
        prl = max(-dx, -dy);
        for (auto con: getDesign()->getTech()->getLayer(lNum)->getCutSpacing()) {
          hasViol = false;
          //reqDist = con->getCutSpacing();
          reqDistSquare = con->getCutSpacing() * con->getCutSpacing();
          currDistSquare = con->hasCenterToCenter() ? c2cSquare : distSquare;
          if (con->hasSameNet()) {
            continue;
          }
          if (con->isLayer()) {
            ;
          } else if (con->isAdjacentCuts()) {
            // OBS always count as within distance instead of cut spacing
            if (isBlockage) {
              reqDistSquare = con->getCutWithin() * con->getCutWithin();
            }
            if (currDistSquare < reqDistSquare) {
              hasViol = true;
              // should disable hasViol and modify this part to new grid graph
            }
          } else if (con->isParallelOverlap()) {
            if (prl > 0 && currDistSquare < reqDistSquare) {
              hasViol = true;
            }
          } else if (con->isArea()) {
            auto currArea = max(box.length() * box.width(), tmpBx.length() * tmpBx.width());
            if (currArea >= con->getCutArea() && currDistSquare < reqDistSquare) {
              hasViol = true;
            }
          } else {
            if (currDistSquare < reqDistSquare) {
              hasViol = true;
            }
          }
          if (hasViol) {
            switch(type) {
              case 0:
                gridGraph.subDRCCostVia(i, j, z); // safe access
                break;
              case 1:
                gridGraph.addDRCCostVia(i, j, z); // safe access
                break;
              case 2:
                gridGraph.subShapeCostVia(i, j, z); // safe access
                break;
              case 3:
                gridGraph.addShapeCostVia(i, j, z); // safe access
                break;
              default:
                ;
            }
            //if (isAddPathCost) {
            //  gridGraph.addDRCCostVia(i, j, z);
            //} else {
            //  gridGraph.subDRCCostVia(i, j, z);
            //}
            if (QUICKDRCTEST) {
              cout <<"    (" <<i <<", " <<j <<", " <<z <<") U cutSpc" <<endl;
            }
            break;
          }
        }
      }
    }
  }
}

/*inline*/ void FlexDRWorker::modInterLayerCutSpacingCost(const frBox &box, frMIdx z, int type, bool isUpperVia, bool isBlockage) {
  auto cutLayerNum1 = gridGraph.getLayerNum(z) + 1;
  auto cutLayerNum2 = isUpperVia ? cutLayerNum1 + 2 : cutLayerNum1 - 2;
  auto z2 = isUpperVia ? z + 1 : z - 1;

  frViaDef* viaDef = nullptr;
  if (isUpperVia) {
    viaDef = (cutLayerNum2 <= getDesign()->getTech()->getTopLayerNum()) ?
             getDesign()->getTech()->getLayer(cutLayerNum2)->getDefaultViaDef() :
             nullptr;
  } else {
    viaDef = (cutLayerNum2 >= getDesign()->getTech()->getBottomLayerNum()) ?
             getDesign()->getTech()->getLayer(cutLayerNum2)->getDefaultViaDef() :
             nullptr;
  }
  if (viaDef == nullptr) {
    return;
  }
  frCutSpacingConstraint* con = getDesign()->getTech()->getLayer(cutLayerNum1)->getInterLayerCutSpacing(cutLayerNum2, false);
  if (con == nullptr) {
    con = getDesign()->getTech()->getLayer(cutLayerNum2)->getInterLayerCutSpacing(cutLayerNum1, false);
  }
  if (con == nullptr) {
    return;
  }
  // obj1 = curr obj
  // obj2 = other obj
  // default via dimension
  frVia via(viaDef);
  frBox viaBox(0,0,0,0);
  via.getCutBBox(viaBox);

  // spacing value needed
  frCoord bloatDist = con->getCutSpacing();
  //frCoord bloatDistSquare = bloatDist * bloatDist;

  FlexMazeIdx mIdx1;
  FlexMazeIdx mIdx2;
  // assumes width always > 2
  frBox bx(box.left()   - bloatDist - (viaBox.right() - 0) + 1,
           box.bottom() - bloatDist - (viaBox.top() - 0) + 1,
           box.right()  + bloatDist + (0 - viaBox.left())  - 1,
           box.top()    + bloatDist + (0 - viaBox.bottom()) - 1);
  gridGraph.getIdxBox(mIdx1, mIdx2, bx);

  frPoint pt;
  frBox tmpBx;
  frCoord distSquare = 0;
  frCoord c2cSquare = 0;
  frCoord dx, dy/*, prl*/;
  frTransform xform;
  //frCoord reqDist = 0;
  frCoord reqDistSquare = 0;
  frPoint boxCenter, tmpBxCenter;
  boxCenter.set((box.left() + box.right()) / 2, (box.bottom() + box.top()) / 2);
  frCoord currDistSquare = 0;
  bool hasViol = false;
  for (int i = mIdx1.x(); i <= mIdx2.x(); i++) {
    for (int j = mIdx1.y(); j <= mIdx2.y(); j++) {
      for (auto &uFig: via.getViaDef()->getCutFigs()) {
        auto obj = static_cast<frRect*>(uFig.get());
        gridGraph.getPoint(pt, i, j);
        xform.set(pt);
        obj->getBBox(tmpBx);
        //tmpBx.set(viaBox);
        tmpBx.transform(xform);
        tmpBxCenter.set((tmpBx.left() + tmpBx.right()) / 2, (tmpBx.bottom() + tmpBx.top()) / 2);
        distSquare = box2boxDistSquareNew(box, tmpBx, dx, dy);
        c2cSquare = (boxCenter.x() - tmpBxCenter.x()) * (boxCenter.x() - tmpBxCenter.x()) +
                    (boxCenter.y() - tmpBxCenter.y()) * (boxCenter.y() - tmpBxCenter.y());
        //prl = max(-dx, -dy);
        hasViol = false;
        //reqDist = con->getCutSpacing();
        reqDistSquare = con->getCutSpacing() * con->getCutSpacing();
        currDistSquare = con->hasCenterToCenter() ? c2cSquare : distSquare;
        if (currDistSquare < reqDistSquare) {
          hasViol = true;
        }
        if (hasViol) {
          switch(type) {
            case 0:
              gridGraph.subDRCCostVia(i, j, z2); // safe access
              break;
            case 1:
              gridGraph.addDRCCostVia(i, j, z2); // safe access
              break;
            case 2:
              gridGraph.subShapeCostVia(i, j, z2); // safe access
              break;
            case 3:
              gridGraph.addShapeCostVia(i, j, z2); // safe access
              break;
            default:
              ;
          }
          //if (isAddPathCost) {
          //  gridGraph.addDRCCostVia(i, j, z);
          //} else {
          //  gridGraph.subDRCCostVia(i, j, z);
          //}
          if (QUICKDRCTEST) {
          //if (true) {
            if (isUpperVia) {
              cout <<"    (" <<i <<", " <<j <<", " <<z <<") U inter layer cutSpc" <<endl;
            } else {
              cout <<"    (" <<i <<", " <<j <<", " <<z <<") D inter layer cutSpc" <<endl;
            }
          }
          break;
        }
      }
    }
  }
}

void FlexDRWorker::addPathCost(drConnFig *connFig) {
  modPathCost(connFig, 1);
}

void FlexDRWorker::subPathCost(drConnFig *connFig) {
  modPathCost(connFig, 0);
}

/*inline*/ void FlexDRWorker::modPathCost(drConnFig *connFig, int type) {
  if (connFig->typeId() == drcPathSeg) {
    auto obj = static_cast<drPathSeg*>(connFig);
    //auto net = obj->getNet();
    FlexMazeIdx bi, ei;
    obj->getMazeIdx(bi, ei);
    if (QUICKDRCTEST) {
      cout <<"  ";
      if (type) {
        cout <<"add";
      } else {
        cout <<"sub";
      }
      cout <<"PsCost for " <<bi <<" -- " <<ei <<endl;
    }
    // new
    frBox box;
    obj->getBBox(box);

    //modMinSpacingCostPlaner(net, box, bi.z(), isAddPathCost);
    //modMinSpacingCostVia(box, bi.z(), isAddPathCost, true,  true);
    //modMinSpacingCostVia(box, bi.z(), isAddPathCost, false, true);
    modMinSpacingCostPlaner(box, bi.z(), type);
    modMinSpacingCostVia(box, bi.z(), type, true,  true);
    modMinSpacingCostVia(box, bi.z(), type, false, true);
    modViaForbiddenThrough(bi, ei, type);
    //modMinSpacingCost(net, box, bi.z(), isAddPathCost, true);
    //modEolSpacingCost(box, bi.z(), isAddPathCost);
    // wrong way wire cannot have eol problem: (1) with via at end, then via will add eol cost; (2) with pref-dir wire, then not eol edge
    bool isHLayer = (getDesign()->getTech()->getLayer(gridGraph.getLayerNum(bi.z()))->getDir() == frPrefRoutingDirEnum::frcHorzPrefRoutingDir);
    if (isHLayer == (bi.y() == ei.y())) {
      modEolSpacingCost(box, bi.z(), type);
    }
  } else if (connFig->typeId() == drcPatchWire) {
    auto obj = static_cast<drPatchWire*>(connFig);
    //auto net = obj->getNet();
    frMIdx zIdx = gridGraph.getMazeZIdx(obj->getLayerNum());
    // FlexMazeIdx bi, ei;
    // obj->getMazeIdx(bi, ei);
    // if (TEST) {
    //   cout <<"  ";
    //   if (isAddPathCost) {
    //     cout <<"add";
    //   } else {
    //     cout <<"sub";
    //   }
    //   cout <<"PsCost for " <<bi <<" -- " <<ei <<endl;
    // }
    // new
    frBox box;
    obj->getBBox(box);

    //modMinSpacingCostPlaner(net, box, zIdx, isAddPathCost);
    //modMinSpacingCostVia(box, zIdx, isAddPathCost, true,  true);
    //modMinSpacingCostVia(box, zIdx, isAddPathCost, false, true);
    modMinSpacingCostPlaner(box, zIdx, type);
    modMinSpacingCostVia(box, zIdx, type, true,  true);
    modMinSpacingCostVia(box, zIdx, type, false, true);
    //modMinSpacingCost(net, box, bi.z(), isAddPathCost, true);
    //modEolSpacingCost(box, zIdx, isAddPathCost);
    modEolSpacingCost(box, zIdx, type);
  } else if (connFig->typeId() == drcVia) {
    auto obj = static_cast<drVia*>(connFig);
    //auto net = obj->getNet();
    FlexMazeIdx bi, ei;
    obj->getMazeIdx(bi, ei);
    if (QUICKDRCTEST) {
      cout <<"  ";
      if (type) {
        cout <<"add";
      } else {
        cout <<"sub";
      }
      cout <<"ViaCost for " <<bi <<" -- " <<ei <<endl;
    }
    // new

    frBox box;
    obj->getLayer1BBox(box); // assumes enclosure for via is always rectangle

    //modMinSpacingCostPlaner(net, box, bi.z(), isAddPathCost);
    //modMinSpacingCostVia(box, bi.z(), isAddPathCost, true,  false);
    //modMinSpacingCostVia(box, bi.z(), isAddPathCost, false, false);
    modMinSpacingCostPlaner(box, bi.z(), type);
    modMinSpacingCostVia(box, bi.z(), type, true,  false);
    modMinSpacingCostVia(box, bi.z(), type, false, false);
    //modMinSpacingCost(net, box, bi.z(), isAddPathCost, false);
    //modEolSpacingCost(box, bi.z(), isAddPathCost);
    modEolSpacingCost(box, bi.z(), type);

    obj->getLayer2BBox(box); // assumes enclosure for via is always rectangle

    //modMinSpacingCostPlaner(net, box, ei.z(), isAddPathCost);
    //modMinSpacingCostVia(box, ei.z(), isAddPathCost, true,  false);
    //modMinSpacingCostVia(box, ei.z(), isAddPathCost, false, false);
    modMinSpacingCostPlaner(box, ei.z(), type);
    modMinSpacingCostVia(box, ei.z(), type, true,  false);
    modMinSpacingCostVia(box, ei.z(), type, false, false);
    //modMinSpacingCost(net, box, ei.z(), isAddPathCost, false);
    //modEolSpacingCost(box, ei.z(), isAddPathCost);
    modEolSpacingCost(box, ei.z(), type);

    //obj->getCutBBox(box);
    frTransform xform;
    frPoint pt;
    obj->getOrigin(pt);
    xform.set(pt);
    for (auto &uFig: obj->getViaDef()->getCutFigs()) {
      //if (uFig->typeId() == frcRect) {
        auto rect = static_cast<frRect*>(uFig.get());
        rect->getBBox(box);
        box.transform(xform);
        //modCutSpacingCost(box, bi.z(), isAddPathCost);
        modCutSpacingCost(box, bi.z(), type);
        modInterLayerCutSpacingCost(box, bi.z(), type, true);
        modInterLayerCutSpacingCost(box, bi.z(), type, false);
      //}
    }
  }
}
