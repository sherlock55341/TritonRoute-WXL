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

#pragma once

#include "db/tech/frConstraintBase.h"
#include "db/tech/frViaDef.h"

namespace fr {
  class frLef58CutClassConstraint : public frConstraint {
  public:
    friend class io::Parser;
    // constructors;
    frLef58CutClassConstraint() {}
    // getters
    frCollection< std::shared_ptr<frLef58CutClass> > getCutClasses() const {
      frCollection<std::shared_ptr<frLef58CutClass> > sol;
      std::transform(cutClasses.begin(), cutClasses.end(),
                     std::back_inserter(sol),
                     [](auto &kv) {return kv.second;});
      return sol;
    }
    // setters
    void addToCutClass(const std::shared_ptr<frLef58CutClass> &in) {
      cutClasses[in->getName()] = in;
    }
    // others
    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcLef58CutClassConstraint;
    }
  protected:
    std::map<frString, std::shared_ptr<frLef58CutClass> > cutClasses;
  };

  // recheck constraint for negative rules

  class frLef58CutSpacingTableLayerConstraint : public frConstraint {
  public:
    // constructors
    frLef58CutSpacingTableLayerConstraint(): secondLayerNum(0), nonZeroEnc(false) {}
    // getters
    frLayerNum getSecondLayerNum() const {
      return secondLayerNum;
    }
    bool isNonZeroEnc() const {
      return nonZeroEnc;
    }
    // setters
    void setSecondLayerNum(frLayerNum in) {
      secondLayerNum = in;
    }
    void setNonZeroEnc(bool in) {
      nonZeroEnc = in;
    }
    // others
    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcLef58CutSpacingTableLayerConstraint;
    }
  protected:
    frLayerNum secondLayerNum;
    bool       nonZeroEnc;
  };

  class frLef58CutSpacingTablePrlConstraint : public frConstraint {
  public:
    // constructors
    frLef58CutSpacingTablePrlConstraint(): prl(0), horizontal(false), vertical(false),
                                           maxXY(false) {}
    // getters
    frCoord getPrl() const {
      return prl;
    }
    bool isHorizontal() const {
      return horizontal;
    }
    bool isVertical() const {
      return vertical;
    }
    bool isMaxXY() const {
      return maxXY;
    }
    // setters
    void setPrl(frCoord in) {
      prl = in;
    }
    void setHorizontal(bool in) {
      horizontal = in;
    }
    void setVertical(bool in) {
      vertical = in;
    }
    void setMaxXY(bool in) {
      maxXY = in;
    }
    // others
    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcLef58CutSpacingTablePrlConstraint;
    }
  protected:
    frCoord prl;
    bool    horizontal;
    bool    vertical;
    bool    maxXY;
  };

  // LEF58 cut spacing table
  class frLef58CutSpacingTableConstraint : public frConstraint {
  public:
    // constructor
    frLef58CutSpacingTableConstraint(): cutClassHasAll(false), defaultCutSpacing(0) {}
    // getter
    std::shared_ptr<fr2DLookupTbl<frString, frString, std::pair<frCoord, frCoord> > > getCutClassTbl() const {
      return cutClassTbl;
    }
    bool hasPrlConstraint() const {
      return (prlConstraint) ? true : false;
    }
    std::shared_ptr<frLef58CutSpacingTablePrlConstraint> getPrlConstraint() const {
      return prlConstraint;
    }
    bool hasLayerConstraint() const {
      return (layerConstraint) ? true : false;
    }
    std::shared_ptr<frLef58CutSpacingTableLayerConstraint> getLayerConstraint() const {
      return layerConstraint;
    }
    bool hasAll() const {
      return cutClassHasAll;
    }
    frCoord getDefaultCutSpacing() const {
      return defaultCutSpacing;
    }
    // setter
    void setCutClassTbl(std::shared_ptr<fr2DLookupTbl<frString, frString, std::pair<frCoord, frCoord> > > &in) {
      cutClassTbl = in;
    }
    void setPrlConstraint(const std::shared_ptr<frLef58CutSpacingTablePrlConstraint> &in) {
      prlConstraint = in;
    }
    void setLayerConstraint(const std::shared_ptr<frLef58CutSpacingTableLayerConstraint> &in) {
      layerConstraint = in;
    }
    void setAll(bool in) {
      cutClassHasAll = in;
    }
    void setDefaultCutSpacing(frCoord in) {
      defaultCutSpacing = in;
    }
    // others
    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcLef58CutSpacingTableConstraint;
    }
  protected:
    std::shared_ptr<fr2DLookupTbl<frString, frString, std::pair<frCoord, frCoord> > > cutClassTbl;
    std::shared_ptr<frLef58CutSpacingTablePrlConstraint>                              prlConstraint;
    std::shared_ptr<frLef58CutSpacingTableLayerConstraint>                            layerConstraint;
    bool                                                                              cutClassHasAll;
    frCoord                                                                           defaultCutSpacing;
  };

  // ADJACENTCUTS
  class frCutSpacingConstraint : public frConstraint {
  public:
  // constructor
  frCutSpacingConstraint() {}
  frCutSpacingConstraint(
    frCoord &cutSpacingIn,
    bool centerToCenterIn,
    bool sameNetIn,
    frString secondLayerNameIn,
    bool stackIn,
    int adjacentCutsIn,
    frCoord cutWithinIn,
    bool isExceptSamePGNetIn,
    bool isParallelOverlapIn,
    frCoord cutAreaIn,
    int twoCutsIn = -1
  ) {
    cutSpacing = cutSpacingIn;
    centerToCenter = centerToCenterIn;
    sameNet = sameNetIn;
    secondLayerName = secondLayerNameIn;
    stack = stackIn;
    adjacentCuts = adjacentCutsIn;
    cutWithin = cutWithinIn;
    exceptSamePGNet = isExceptSamePGNetIn;
    parallelOverlap = isParallelOverlapIn;
    cutArea = cutAreaIn;
    twoCuts = twoCutsIn;
  }
  // getter
  bool hasCenterToCenter() const {
    return centerToCenter;
  }
  bool getCenterToCenter() const {
    return centerToCenter;
  }
  bool getSameNet() const {
    return sameNet;
  }
  bool hasSameNet() const {
    return sameNet;
  }
  frCutSpacingConstraint *getSameNetConstraint() {
    return sameNetConstraint;
  }
  bool getStack() const {
    return stack;
  }
  bool hasStack() const {
    return stack;
  }
  bool isLayer() const {
    return !(secondLayerName.empty());
  }
  const frString& getSecondLayerName() const {
    return secondLayerName;
  }
  bool hasSecondLayer() const {
    return (secondLayerNum != -1);
  }
  frLayerNum getSecondLayerNum() const {
    return secondLayerNum;
  }
  bool isAdjacentCuts() const {
    return (adjacentCuts != -1);
  }
  int getAdjacentCuts() const {
    return adjacentCuts;
  }
  frCoord getCutWithin() const {
    return cutWithin;
  }
  bool hasExceptSamePGNet() const {
    return exceptSamePGNet;
  }
  bool getExceptSamePGNet() const {
    return exceptSamePGNet;
  }
  bool isParallelOverlap() const {
    return parallelOverlap;
  }
  bool getParallelOverlap() const {
    return parallelOverlap;
  }
  bool isArea() const {
    return !(cutArea == -1);
  }
  bool getCutArea() const {
    return cutArea;
  }
  frCoord getCutSpacing() const {
    return cutSpacing;
  }
  frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcCutSpacingConstraint;
  }
  // LEF58 related
  bool isTwoCuts() const {
    return (twoCuts == -1);
  }
  int getTwoCuts() const {
    return twoCuts;
  }



  // setter

  void setSecondLayerNum(int secondLayerNumIn) {
    secondLayerNum = secondLayerNumIn;
  }

  void setSameNetConstraint(frCutSpacingConstraint *in) {
    sameNetConstraint = in;
  }

  protected:
    frCoord cutSpacing = -1;
    bool centerToCenter = false;
    bool sameNet = false;
    frCutSpacingConstraint *sameNetConstraint = nullptr;
    bool stack = false;
    bool exceptSamePGNet = false;
    bool parallelOverlap = false;
    frString secondLayerName;
    frLayerNum secondLayerNum = -1;
    int adjacentCuts = -1;
    frCoord cutWithin = -1;
    frCoord cutArea = -1;
    // LEF58 related
    int twoCuts = -1;

  };

  // LEF58_SPACING for cut layer (new)
  class frLef58CutSpacingConstraint : public frConstraint {
  public:
    // constructor
    frLef58CutSpacingConstraint(): cutSpacing(-1), sameMask(false), maxXY(false), centerToCenter(false), sameNet(false),
                                   sameMetal(false), sameVia(false), secondLayerName(""), secondLayerNum(-1),
                                   stack(false), orthogonalSpacing(-1), cutClassName(""), cutClassIdx(-1),
                                   shortEdgeOnly(false), prl(-1), concaveCorner(false), width(-1),
                                   enclosure(-1), edgeLength(-1), parLength(-1), parWithin(-1), edgeEnclosure(-1),
                                   adjEnclosure(-1), extension(-1), eolWidth(-1), minLength(-1), maskOverlap(false),
                                   wrongDirection(false), adjacentCuts(-1), exactAlignedCut(-1), twoCuts(-1),
                                   twoCutsSpacing(-1), sameCut(false), cutWithin1(-1), cutWithin2(-1),
                                   exceptSamePGNet(false), exceptAllWithin(-1), above(false), below(false),
                                   toAll(false), noPrl(false), sideParallelOverlap(false), parallelOverlap(false),
                                   exceptSameNet(false), exceptSameMetal(false), exceptSameMetalOverlap(false),
                                   exceptSameVia(false), within(-1), longEdgeOnly(false), exceptTwoEdges(false),
                                   numCut(-1), cutArea(-1) {}
    // getters
    // is == what rules have; has == what derived from values
    frCoord getCutSpacing() const {
      return cutSpacing;
    }
    bool isSameMask() const {
      return sameMask;
    }
    bool isMaxXY() const {
      return maxXY;
    }
    bool isCenterToCenter() const {
      return centerToCenter;
    }
    bool isSameNet() const {
      return sameNet;
    }
    bool isSameMetal() const {
      return sameMetal;
    }
    bool isSameVia() const {
      return sameVia;
    }
    std::string getSecondLayerName() const {
      return secondLayerName;
    }
    bool hasSecondLayer() const {
      return (secondLayerNum != -1 || secondLayerName != std::string(""));
    }
    frLayerNum getSecondLayerNum() const {
      return secondLayerNum;
    }
    bool isStack() const {
      return stack;
    }
    bool hasOrthogonalSpacing() const {
      return (orthogonalSpacing != -1);
    }
    std::string getCutClassName() const {
      return cutClassName;
    }
    bool hasCutClass() const {
      return (cutClassIdx != -1 || cutClassName != std::string(""));
    }
    int getCutClassIdx() const {
      return cutClassIdx;
    }
    bool isShortEdgeOnly() const {
      return shortEdgeOnly;
    }
    bool hasPrl() const {
      return (prl != -1);
    }
    frCoord getPrl() const {
      return prl;
    }
    bool isConcaveCorner() const {
      return concaveCorner;
    }
    bool hasWidth() const {
      return (width != -1);
    }
    frCoord getWidth() const {
      return width;
    }
    bool hasEnclosure() const {
      return (enclosure != -1);
    }
    frCoord getEnclosure() const {
      return enclosure;
    }
    bool hasEdgeLength() const {
      return (edgeLength != -1);
    }
    frCoord getEdgeLength() const {
      return edgeLength;
    }
    bool hasParallel() const {
      return (parLength != -1);
    }
    frCoord getParlength() const {
      return parLength;
    }
    frCoord getParWithin() const {
      return parWithin;
    }
    frCoord getEdgeEnclosure() const {
      return edgeEnclosure;
    }
    frCoord getAdjEnclosure() const {
      return adjEnclosure;
    }
    bool hasExtension() const {
      return (extension != -1);
    }
    frCoord getExtension() const {
      return extension;
    }
    bool hasNonEolConvexCorner() const {
      return (eolWidth != -1);
    }
    frCoord getEolWidth() const {
      return eolWidth;
    }
    bool hasMinLength() const {
      return (minLength != -1);
    }
    frCoord getMinLength() const {
      return minLength;
    }
    bool hasAboveWidth() const {
      return (width != -1);
    }
    bool isMaskOverlap() const {
      return maskOverlap;
    }
    bool isWrongDirection() const {
      return wrongDirection;
    }
    bool hasAdjacentCuts() const {
      return (adjacentCuts != -1);
    }
    int getAdjacentCuts() const {
      return adjacentCuts;
    }
    bool hasExactAligned() const {
      return (exactAlignedCut != -1);
    }
    int getExactAligned() const {
      return exactAlignedCut;
    }
    bool hasTwoCuts() const {
      return (twoCuts != -1);
    }
    int getTwoCuts() const {
      return twoCuts;
    }
    bool hasTwoCutsSpacing() const {
      return (twoCutsSpacing != -1);
    }
    frCoord getTwoCutsSpacing() const {
      return twoCutsSpacing;
    }
    bool isSameCut() const {
      return sameCut;
    }
    // cutWithin2 is always used as upper bound
    bool hasTwoCutWithin() const {
      return (cutWithin1 != -1);
    }
    frCoord getCutWithin() const {
      return cutWithin2;
    }
    frCoord getCutWithin1() const {
      return cutWithin1;
    }
    frCoord getCutWithin2() const {
      return cutWithin2;
    }
    bool isExceptSamePGNet() const {
      return exceptSamePGNet;
    }
    bool hasExceptAllWithin() const {
      return (exceptAllWithin != -1);
    }
    frCoord getExceptAllWithin() const {
      return exceptAllWithin;
    }
    bool isAbove() const {
      return above;
    }
    bool isBelow() const {
      return below;
    }
    bool isToAll() const {
      return toAll;
    }
    bool isNoPrl() const {
      return noPrl;
    }
    bool isSideParallelOverlap() const {
      return sideParallelOverlap;
    }
    bool isParallelOverlap() const {
      return parallelOverlap;
    }
    bool isExceptSameNet() const {
      return exceptSameNet;
    }
    bool isExceptSameMetal() const {
      return exceptSameMetal;
    }
    bool isExceptSameMetalOverlap() const {
      return exceptSameMetalOverlap;
    }
    bool isExceptSameVia() const {
      return exceptSameVia;
    }
    bool hasParallelWithin() const {
      return (within != -1);
    }
    frCoord getWithin() const {
      return within;
    }
    bool isLongEdgeOnly() const {
      return longEdgeOnly;
    }
    bool hasSameMetalSharedEdge() const {
      return (parWithin != -1);
    }
    bool isExceptTwoEdges() const {
      return exceptTwoEdges;
    }
    bool hasExceptSameVia() const {
      return (numCut != -1);
    }
    bool hasArea() const {
      return (cutArea != -1);
    }
    frCoord getCutArea() const {
      return cutArea;
    }
    // setters
    void setCutSpacing(frCoord in) {
      cutSpacing = in;
    }
    void setSameMask(bool in) {
      sameMask = in;
    }
    void setMaxXY(bool in) {
      maxXY = in;
    }
    void setCenterToCenter(bool in) {
      centerToCenter = in;
    }
    void setSameNet(bool in) {
      sameNet = in;
    }
    void setSameMetal(bool in) {
      sameMetal = in;
    }
    void setSameVia(bool in) {
      sameVia = in;
    }
    void setSecondLayerName(const std::string &in) {
      secondLayerName = in;
    }
    void setSecondLayerNum(frLayerNum in) {
      secondLayerNum = in;
    }
    void setStack(bool in) {
      stack = in;
    }
    void setOrthogonalSpacing(frCoord in) {
      orthogonalSpacing = in;
    }
    void setCutClassName(const std::string &in) {
      cutClassName = in;
    }
    void setCutClassIdx(int in) {
      cutClassIdx = in;
    }
    void setShortEdgeOnly(bool in) {
      shortEdgeOnly = in;
    }
    void setPrl(frCoord in) {
      prl = in;
    }
    void setConcaveCorner(bool in) {
      concaveCorner = in;
    }
    void setWidth(frCoord in) {
      width = in;
    }
    void setEnclosure(frCoord in) {
      enclosure = in;
    }
    void setEdgeLength(frCoord in) {
      edgeLength = in;
    }
    void setParLength(frCoord in) {
      parLength = in;
    }
    void setParWithin(frCoord in) {
      parWithin = in;
    }
    void setEdgeEnclosure(frCoord in) {
      edgeEnclosure = in;
    }
    void setAdjEnclosure(frCoord in) {
      adjEnclosure = in;
    }
    void setExtension(frCoord in) {
      extension = in;
    }
    void setEolWidth(frCoord in) {
      eolWidth = in;
    }
    void setMinLength(frCoord in) {
      minLength = in;
    }
    void setMaskOverlap(bool in) {
      maskOverlap = in;
    }
    void setWrongDirection(bool in) {
      wrongDirection = in;
    }
    void setAdjacentCuts(int in) {
      adjacentCuts = in;
    }
    void setExactAlignedCut(int in) {
      exactAlignedCut = in;
    }
    void setTwoCuts(int in) {
      twoCuts = in;
    }
    void setTwoCutsSpacing(frCoord in) {
      twoCutsSpacing = in;
    }
    void setSameCut(bool in) {
      sameCut = in;
    }
    void setCutWithin(frCoord in) {
      cutWithin2 = in;
    }
    void setCutWithin1(frCoord in) {
      cutWithin1 = in;
    }
    void setCutWithin2(frCoord in) {
      cutWithin2 = in;
    }
    void setExceptSamePGNet(bool in) {
      exceptSamePGNet = in;
    }
    void setExceptAllWithin(frCoord in) {
      exceptAllWithin = in;
    }
    void setAbove(bool in) {
      above = in;
    }
    void setBelow(bool in) {
      below = in;
    }
    void setToAll(bool in) {
      toAll = in;
    }
    void setNoPrl(bool in) {
      noPrl = in;
    }
    void setSideParallelOverlap(bool in) {
      sideParallelOverlap = in;
    }
    void setExceptSameNet(bool in) {
      exceptSameNet = in;
    }
    void setExceptSameMetal(bool in) {
      exceptSameMetal = in;
    }
    void setExceptSameMetalOverlap(bool in) {
      exceptSameMetalOverlap = in;
    }
    void setExceptSameVia(bool in) {
      exceptSameVia = in;
    }
    void setWithin(frCoord in) {
      within = in;
    }
    void setLongEdgeOnly(bool in) {
      longEdgeOnly = in;
    }
    void setExceptTwoEdges(bool in) {
      exceptTwoEdges = in;
    }
    void setNumCut(int in) {
      numCut = in;
    }
    void setCutArea(frCoord in) {
      cutArea = in;
    }

    // others
    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcLef58CutSpacingConstraint;
    }

  protected:
    frCoord cutSpacing;
    bool sameMask;
    bool maxXY;
    bool centerToCenter;
    bool sameNet;
    bool sameMetal;
    bool sameVia;
    std::string secondLayerName;
    frLayerNum secondLayerNum;
    bool stack;
    frCoord orthogonalSpacing;
    std::string cutClassName;
    int cutClassIdx;
    bool shortEdgeOnly;
    frCoord prl;
    bool concaveCorner;
    frCoord width;
    frCoord enclosure;
    frCoord edgeLength;
    frCoord parLength;
    frCoord parWithin;
    frCoord edgeEnclosure;
    frCoord adjEnclosure;
    frCoord extension;
    frCoord eolWidth;
    frCoord minLength;
    bool maskOverlap;
    bool wrongDirection;
    int adjacentCuts;
    int exactAlignedCut;
    int twoCuts;
    frCoord twoCutsSpacing;
    bool sameCut;
    frCoord cutWithin1;
    frCoord cutWithin2;
    bool exceptSamePGNet;
    frCoord exceptAllWithin;
    bool above;
    bool below;
    bool toAll;
    bool noPrl;
    bool sideParallelOverlap;
    bool parallelOverlap;
    bool exceptSameNet;
    bool exceptSameMetal;
    bool exceptSameMetalOverlap;
    bool exceptSameVia;
    frCoord within;
    bool longEdgeOnly;
    bool exceptTwoEdges;
    int numCut;
    frCoord cutArea;
  };
} // namespace fr
