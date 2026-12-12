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

namespace fr {
  // SPACING Constraints
  class frSpacingConstraint : public frConstraint {
  public:
    frSpacingConstraint(): minSpacing(0) {}
    frSpacingConstraint(frCoord &minSpacingIn): minSpacing(minSpacingIn) {}

    // getter
    frCoord getMinSpacing() const {
      return minSpacing;
    }
    // setter
    void setMinSpacing(frCoord &minSpacingIn) {
      minSpacing = minSpacingIn;
    }
    // check
    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcSpacingConstraint;
    }
  protected:
    frCoord minSpacing;
  };

  class frSpacingSamenetConstraint : public frSpacingConstraint {
  public:
    frSpacingSamenetConstraint(): frSpacingConstraint(), pgonly(false) {}
    frSpacingSamenetConstraint(frCoord minSpacingIn, bool pgonlyIn): frSpacingConstraint(minSpacingIn), pgonly(pgonlyIn) {}
    // getter
    bool hasPGonly() const {
      return pgonly;
    }
    // setter
    void setPGonly(bool in) {
      pgonly = in;
    }
    // check
    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcSpacingSamenetConstraint;
    }
  protected:
    bool pgonly;
  };

  // PARALLELEDGE
  //class frSpacingEndOfLineParallelEdgeConstraint : public frConstraint {
  //public:
  //  // constructor
  //  frSpacingEndOfLineParallelEdgeConstraint(): parSpace(0), parWithin(0), isTwoEdges(false) {}
  //  frSpacingEndOfLineParallelEdgeConstraint(frCoord parSpaceIn, frCoord parWithinIn, bool isTwoEdgesIn)
  //    : parSpace(parSpaceIn), parWithin(parWithinIn), isTwoEdges(isTwoEdgesIn) {}
  //  // getters
  //  frCoord getParSpace() const {
  //    return parSpace;
  //  }
  //  frCoord getParWithin() const {
  //    return parWithin;
  //  }
  //  bool hasTwoEdges() const {
  //    return isTwoEdges;
  //  }
  //  // setters
  //  void setParSpace(frCoord parSpaceIn) {
  //    parSpace = parSpaceIn;
  //  }
  //  void setParWithin(frCoord parWithinIn) {
  //    parWithin = parWithinIn;
  //  }
  //  void setTwoEdges(bool isTwoEdgesIn) {
  //    isTwoEdges = isTwoEdgesIn;
  //  }
  //  frConstraintTypeEnum typeId() const override {
  //    return frConstraintTypeEnum::frcSpacingEndOfLineParallelEdgeConstraint;
  //  }

  //protected:
  //  frCoord parSpace, parWithin;
  //  bool isTwoEdges;
  //};

  //class frLef58SpacingEndOfLineParallelEdgeConstraint : public frSpacingEndOfLineParallelEdgeConstraint {
  //public:
  //  // constructors
  //  frLef58SpacingEndOfLineParallelEdgeConstraint(): frSpacingEndOfLineParallelEdgeConstraint(), subtractEolWidth(false) {}
  //  // getters
  //  bool hasSubtractEolWidth() const {
  //    return subtractEolWidth;
  //  }
  //  // setters
  //  void setSubtractEolWidth(bool in) {
  //    subtractEolWidth = in;
  //  }
  //  // others
  //  frConstraintTypeEnum typeId() const override {
  //    return frConstraintTypeEnum::frcLef58SpacingEndOfLineParallelEdgeConstraint;
  //  }
  //protected:
  //  bool subtractEolWidth;
  //};

  // EOL spacing
  class frSpacingEndOfLineConstraint : public frSpacingConstraint {
  public:
    // constructor
    frSpacingEndOfLineConstraint(): frSpacingConstraint(),
                                    eolWidth(-1), eolWithin(-1),
                                    parSpace(-1), parWithin(-1),
                                    isTwoEdges(false) {}
    // getter
    frCoord getEolWidth() const {
      return eolWidth;
    }
    frCoord getEolWithin() const {
      return eolWithin;
    }
    frCoord getParSpace() const {
      return parSpace;
    }
    frCoord getParWithin() const {
      return parWithin;
    }
    bool hasParallelEdge() const {
      return ((parSpace == -1) ? false : true);
    }
    bool hasTwoEdges() const {
      return isTwoEdges;
    }
    //bool hasParallelEdge() const {
    //  return (parallelEdgeConstraint) ? true : false;
    //}
    //std::shared_ptr<frSpacingEndOfLineParallelEdgeConstraint> getParallelEdge() const {
    //  return parallelEdgeConstraint;
    //}
    // setter
    void setEolWithin(frCoord &eolWithinIn) {
      eolWithin = eolWithinIn;
    }
    void setEolWidth(frCoord &eolWidthIn) {
      eolWidth = eolWidthIn;
    }
    void setParSpace(frCoord parSpaceIn) {
      parSpace = parSpaceIn;
    }
    void setParWithin(frCoord parWithinIn) {
      parWithin = parWithinIn;
    }
    void setTwoEdges(bool isTwoEdgesIn) {
      isTwoEdges = isTwoEdgesIn;
    }
    //void setParallelEdge(const std::shared_ptr<frSpacingEndOfLineParallelEdgeConstraint> &parallelEdgeConstraintIn) {
    //  parallelEdgeConstraint = parallelEdgeConstraintIn;
    //}
    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcSpacingEndOfLineConstraint;
    }

  protected:
    frCoord eolWidth, eolWithin;
    frCoord parSpace, parWithin;
    bool isTwoEdges;
    //std::shared_ptr<frSpacingEndOfLineParallelEdgeConstraint> parallelEdgeConstraint;
  };

  // new SPACINGTABLE Constraints
  class frSpacingTablePrlConstraint : public frConstraint {
  public:
    // constructor
    //frSpacingTablePrlConstraint() {}
    frSpacingTablePrlConstraint(const fr2DLookupTbl<frCoord, frCoord, frCoord> &in): tbl(in) {}
    // getter
    const fr2DLookupTbl<frCoord, frCoord, frCoord>& getLookupTbl() const {
      return tbl;
    }
    fr2DLookupTbl<frCoord, frCoord, frCoord>& getLookupTbl() {
      return tbl;
    }
    frCoord find(frCoord width, frCoord prl) const {
      return tbl.find(width, prl);
    }
    frCoord findMin() const {
      return tbl.findMin();
    }
    frCoord findMax() const {
      return tbl.findMax();
    }
    // setter
    void setLookupTbl(const fr2DLookupTbl<frCoord, frCoord, frCoord> &in) {
      tbl = in;
    }
    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcSpacingTablePrlConstraint;
    }
  protected:
    fr2DLookupTbl<frCoord, frCoord, frCoord> tbl;
  };

  struct frSpacingTableTwRowType {
    frSpacingTableTwRowType(frCoord in1, frCoord in2): width(in1), prl(in2) {}
    frCoord width;
    frCoord prl;
    bool operator<(const frSpacingTableTwRowType &b) const {
      return width < b.width || prl < b.prl;
    }
    //bool operator<=(const frSpacingTableTwRowType &b) const {
    //  return width <= b.width || prl <= b.prl;
    //}
    //bool operator>(const frSpacingTableTwRowType &b) const {
    //  return width > b.width || prl > b.prl;
    //}
    //bool operator>=(const frSpacingTableTwRowType &b) const {
    //  return width >= b.width || prl >= b.prl;
    //}
    //bool operator==(const frSpacingTableTwRowType &b) const {
    //  return width == b.width && prl == b.prl;
    //}
    //bool operator!=(const frSpacingTableTwRowType &b) const {
    //  return !(*this == b);
    //}
  };
  // new SPACINGTABLE Constraints
  class frSpacingTableTwConstraint : public frConstraint {
  public:
    // constructor
    //frSpacingTableTwConstraint() {}
    frSpacingTableTwConstraint(const fr2DLookupTbl<frSpacingTableTwRowType, frSpacingTableTwRowType, frCoord> &in): tbl(in) {}
    // getter
    const fr2DLookupTbl<frSpacingTableTwRowType, frSpacingTableTwRowType, frCoord>& getLookupTbl() const {
      return tbl;
    }
    fr2DLookupTbl<frSpacingTableTwRowType, frSpacingTableTwRowType, frCoord>& getLookupTbl() {
      return tbl;
    }
    frCoord find(frCoord width1, frCoord width2, frCoord prl) const {
      return tbl.find(frSpacingTableTwRowType(width1, prl), frSpacingTableTwRowType(width2, prl));
    }
    frCoord findMin() const {
      return tbl.findMin();
    }
    // setter
    void setLookupTbl(const fr2DLookupTbl<frSpacingTableTwRowType, frSpacingTableTwRowType, frCoord> &in) {
      tbl = in;
    }
    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcSpacingTableTwConstraint;
    }
  protected:
    fr2DLookupTbl<frSpacingTableTwRowType, frSpacingTableTwRowType, frCoord> tbl;
  };

  // original SPACINGTABLE Constraints
  class frSpacingTableConstraint : public frConstraint {
  public:
    // constructor
    frSpacingTableConstraint(std::shared_ptr<fr2DLookupTbl<frCoord, frCoord, frCoord> > parallelRunLengthConstraintIn) {
      parallelRunLengthConstraint = parallelRunLengthConstraintIn;
    }
    // getter
    std::shared_ptr<fr2DLookupTbl<frCoord, frCoord, frCoord> > getParallelRunLengthConstraint() {
      return parallelRunLengthConstraint;
    }
    // setter
    void setParallelRunLengthConstraint(std::shared_ptr<fr2DLookupTbl<frCoord, frCoord, frCoord> > &parallelRunLengthConstraintIn) {
      parallelRunLengthConstraint = parallelRunLengthConstraintIn;
    }

    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcSpacingTableConstraint;
    }
  protected:
    std::shared_ptr<fr2DLookupTbl<frCoord, frCoord, frCoord> > parallelRunLengthConstraint;
  };

  class frLef58SpacingTableConstraint : public frSpacingTableConstraint {
  public:
    // constructor
    frLef58SpacingTableConstraint(const std::shared_ptr<fr2DLookupTbl<frCoord, frCoord, frCoord> > &parallelRunLengthConstraintIn,
                                  const std::map<int, std::pair<frCoord, frCoord> > &exceptWithinConstraintIn):
      frSpacingTableConstraint(parallelRunLengthConstraintIn), exceptWithinConstraint(exceptWithinConstraintIn),
      wrongDirection(false), sameMask(false), exceptEol(false), eolWidth(0) {}
    // getter
    bool hasExceptWithin(frCoord val) const {
      auto rowIdx = parallelRunLengthConstraint->getRowIdx(val);
      return (exceptWithinConstraint.find(rowIdx) != exceptWithinConstraint.end());
    }
    std::pair<frCoord, frCoord> getExceptWithin(frCoord val) const {
      auto rowIdx = parallelRunLengthConstraint->getRowIdx(val);
      return exceptWithinConstraint.at(rowIdx);
    }
    bool isWrongDirection() const {
      return wrongDirection;
    }
    bool isSameMask() const {
      return sameMask;
    }
    bool hasExceptEol() const {
      return exceptEol;
    }
    frUInt4 getEolWidth() const {
      return eolWidth;
    }
    // setters
    void setExceptWithinConstraint(std::map<int, std::pair<frCoord, frCoord> > &exceptWithinConstraintIn) {
      exceptWithinConstraint = exceptWithinConstraintIn;
    }
    void setWrongDirection(bool in) {
      wrongDirection = in;
    }
    void setSameMask(bool in) {
      sameMask = in;
    }
    void setEolWidth(frUInt4 in) {
      exceptEol = true;
      eolWidth = in;
    }

    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcLef58SpacingTableConstraint;
    }
  protected:
    //std::shared_ptr<fr1DLookupTbl<frCoord, std::pair<frCoord, frCoord> > > exceptWithinConstraint;
    std::map<frCoord, std::pair<frCoord, frCoord> > exceptWithinConstraint;
    bool wrongDirection;
    bool sameMask;
    bool exceptEol;
    frUInt4 eolWidth;
  };
} // namespace fr
