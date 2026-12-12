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
  class frLef58SpacingEndOfLineWithinEndToEndConstraint : public frConstraint {
  public:
    // constructors
    frLef58SpacingEndOfLineWithinEndToEndConstraint(): endToEndSpace(0), cutSpace(false), oneCutSpace(0),
                                                       twoCutSpace(0), hExtension(false), extension(0),
                                                       wrongDirExtension(false), hOtherEndWidth(false),
                                                       otherEndWidth(0) {}
    // getters
    frCoord getEndToEndSpace() const {
      return endToEndSpace;
    }
    frCoord getOneCutSpace() const {
      return oneCutSpace;
    }
    frCoord getTwoCutSpace() const {
      return twoCutSpace;
    }
    bool hasExtension() const {
      return hExtension;
    }
    frCoord getExtension() const {
      return extension;
    }
    frCoord getWrongDirExtension() const {
      return wrongDirExtension;
    }
    bool hasOtherEndWidth() const {
      return hOtherEndWidth;
    }
    frCoord getOtherEndWidth() const {
      return otherEndWidth;
    }

    // setters
    void setEndToEndSpace(frCoord in) {
      endToEndSpace = in;
    }
    void setCutSpace(frCoord one, frCoord two) {
      oneCutSpace = one;
      twoCutSpace = two;
    }
    void setExtension(frCoord extensionIn) {
      hExtension = true;
      extension = extensionIn;
      wrongDirExtension = extensionIn;
    }
    void setExtension(frCoord extensionIn, frCoord wrongDirExtensionIn) {
      hExtension = true;
      extension = extensionIn;
      wrongDirExtension = wrongDirExtensionIn;
    }
    void setOtherEndWidth(frCoord in) {
      hOtherEndWidth = true;
      otherEndWidth = in;
    }
    // others
    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcLef58SpacingEndOfLineWithinEndToEndConstraint;
    }
  protected:
    frCoord    endToEndSpace;
    bool       cutSpace;
    frCoord    oneCutSpace;
    frCoord    twoCutSpace;
    bool       hExtension;
    frCoord    extension;
    frCoord    wrongDirExtension;
    bool       hOtherEndWidth;
    frCoord    otherEndWidth;
  };

  class frLef58SpacingEndOfLineWithinParallelEdgeConstraint : public frConstraint {
  public:
    // constructors
    frLef58SpacingEndOfLineWithinParallelEdgeConstraint(): subtractEolWidth(false), parSpace(0), parWithin(0),
                                                           hPrl(false), prl(0), hMinLength(false), minLength(0),
                                                           twoEdges(false), sameMetal(false), nonEolCornerOnly(false),
                                                           parallelSameMask(false) {}
    // getters
    bool hasSubtractEolWidth() const {
      return subtractEolWidth;
    }
    frCoord getParSpace() const {
      return parSpace;
    }
    frCoord getParWithin() const {
      return parWithin;
    }
    bool hasPrl() const {
      return hPrl;
    }
    frCoord getPrl() const {
      return prl;
    }
    bool hasMinLength() const {
      return hMinLength;
    }
    frCoord getMinLength() const {
      return minLength;
    }
    bool hasTwoEdges() const {
      return twoEdges;
    }
    bool hasSameMetal() const {
      return sameMetal;
    }
    bool hasNonEolCornerOnly() const {
      return nonEolCornerOnly;
    }
    bool hasParallelSameMask() const {
      return parallelSameMask;
    }
    // setters
    void setSubtractEolWidth(bool in) {
      subtractEolWidth = in;
    }
    void setPar(frCoord parSpaceIn, frCoord parWithinIn) {
      parSpace = parSpaceIn;
      parWithin = parWithinIn;
    }
    void setPrl(frCoord in) {
      hPrl = true;
      prl = in;
    }
    void setMinLength(frCoord in) {
      hMinLength = true;
      minLength = in;
    }
    void setTwoEdges(bool in) {
      twoEdges = in;
    }
    void setSameMetal(bool in) {
      sameMetal = in;
    }
    void setNonEolCornerOnly(bool in) {
      nonEolCornerOnly = in;
    }
    void setParallelSameMask(bool in) {
      parallelSameMask = in;
    }

    // others
    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcLef58SpacingEndOfLineWithinParallelEdgeConstraint;
    }
  protected:
    bool    subtractEolWidth;
    frCoord parSpace;
    frCoord parWithin;
    bool    hPrl;
    frCoord prl;
    bool    hMinLength;
    frCoord minLength;
    bool    twoEdges;
    bool    sameMetal;
    bool    nonEolCornerOnly;
    bool    parallelSameMask;
  };

  class frLef58SpacingEndOfLineWithinMaxMinLengthConstraint : public frConstraint {
  public:
    // constructors
    frLef58SpacingEndOfLineWithinMaxMinLengthConstraint(): maxLength(false), length(0), twoSides(false) {}
    // getters
    frCoord getLength() const {
      return length;
    }
    bool isMaxLength() const {
      return maxLength;
    }
    // setters
    void setLength(bool maxLengthIn, frCoord lengthIn, bool twoSidesIn = false) {
      maxLength = maxLengthIn;
      length    = lengthIn;
      twoSides  = twoSidesIn;
    }
    // others
    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcLef58SpacingEndOfLineWithinMaxMinLengthConstraint;
    }
  protected:
    bool    maxLength;
    frCoord length;
    bool    twoSides;
  };


  class frLef58SpacingEndOfLineWithinConstraint : public frConstraint {
  public:
    // constructors
    frLef58SpacingEndOfLineWithinConstraint(): hOppositeWidth(false), oppositeWidth(0), eolWithin(0),
                                               wrongDirWithin(false), sameMask(false),
                                               endToEndConstraint(nullptr), parallelEdgeConstraint(nullptr) {}
    // getters
    bool hasOppositeWidth() const {
      return hOppositeWidth;
    }
    frCoord getOppositeWidth() const {
      return oppositeWidth;
    }
    frCoord getEolWithin() const {
      return eolWithin;
    }
    frCoord getWrongDirWithin() const {
      return wrongDirWithin;
    }
    bool hasSameMask() const {
      return sameMask;
    }
    bool hasExceptExactWidth() const {
      return false; // skip for now
    }
    bool hasFillConcaveCorner() const {
      return false; // skip for now
    }
    bool hasWithCut() const {
      return false; // skip for now
    }
    bool hasEndPrlSpacing() const {
      return false; // skip for now
    }
    bool hasEndToEndConstraint() const {
      return (endToEndConstraint) ? true : false;
    }
    std::shared_ptr<frLef58SpacingEndOfLineWithinEndToEndConstraint> getEndToEndConstraint() const {
      return endToEndConstraint;
    }
    bool hasMinMaxLength() const {
      return false; // skip for now
    }
    bool hasEqualRectWidth() const {
      return false; // skip for now
    }
    bool hasParallelEdgeConstraint() const {
      return (parallelEdgeConstraint) ? true : false;
    }
    std::shared_ptr<frLef58SpacingEndOfLineWithinParallelEdgeConstraint> getParallelEdgeConstraint() const {
      return parallelEdgeConstraint;
    }
    bool hasMaxMinLengthConstraint() const {
      return (maxMinLengthConstraint) ? true : false;
    }
    std::shared_ptr<frLef58SpacingEndOfLineWithinMaxMinLengthConstraint> getMaxMinLengthConstraint() const {
      return maxMinLengthConstraint;
    }
    bool hasEncloseCut() const {
      return false; // skip for now
    }
    // setters
    void setOppositeWidth(frCoord in) {
      hOppositeWidth = true;
      oppositeWidth = in;
    }
    void setEolWithin(frCoord in) {
      eolWithin = in;
      wrongDirWithin = in;
    }
    void setWrongDirWithin(frCoord in) {
      wrongDirWithin = in;
    }
    void setSameMask(bool in) {
      sameMask = in;
    }
    void setEndToEndConstraint(const std::shared_ptr<frLef58SpacingEndOfLineWithinEndToEndConstraint> &in) {
      endToEndConstraint = in;
    }
    void setParallelEdgeConstraint(const std::shared_ptr<frLef58SpacingEndOfLineWithinParallelEdgeConstraint> &in) {
      parallelEdgeConstraint = in;
    }
    void setMaxMinLengthConstraint(const std::shared_ptr<frLef58SpacingEndOfLineWithinMaxMinLengthConstraint> &in) {
      maxMinLengthConstraint = in;
    }
    // others
    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcLef58SpacingEndOfLineWithinConstraint;
    }
  protected:
    bool                                                                 hOppositeWidth;
    frCoord                                                              oppositeWidth;
    frCoord                                                              eolWithin;
    frCoord                                                              wrongDirWithin;
    bool                                                                 sameMask;
    std::shared_ptr<frLef58SpacingEndOfLineWithinEndToEndConstraint>     endToEndConstraint;
    std::shared_ptr<frLef58SpacingEndOfLineWithinParallelEdgeConstraint> parallelEdgeConstraint;
    std::shared_ptr<frLef58SpacingEndOfLineWithinMaxMinLengthConstraint> maxMinLengthConstraint;
  };

  class frLef58SpacingEndOfLineConstraint : public frConstraint {
  public:
    // constructors
    frLef58SpacingEndOfLineConstraint(): eolSpace(0), eolWidth(0), exactWidth(false),
                                         wrongDirSpacing(false), wrongDirSpace(0),
                                         withinConstraint(nullptr) {}
    // getters
    frCoord getEolSpace() const {
      return eolSpace;
    }
    frCoord getEolWidth() const {
      return eolWidth;
    }
    bool hasExactWidth() const {
      return exactWidth;
    }
    bool hasWrongDirSpacing() const {
      return wrongDirSpacing;
    }
    frCoord getWrongDirSpace() const {
      return wrongDirSpace;
    }
    bool hasWithinConstraint() const {
      return (withinConstraint) ? true : false;
    }
    std::shared_ptr<frLef58SpacingEndOfLineWithinConstraint> getWithinConstraint() const {
      return withinConstraint;
    }
    bool hasToConcaveCornerConstraint() const {
      return false;
    }
    bool hasToNotchLengthConstraint() const {
      return false;
    }
    // setters
    void setEol(frCoord eolSpaceIn, frCoord eolWidthIn, bool exactWidthIn = false) {
      eolSpace = eolSpaceIn;
      eolWidth = eolWidthIn;
      exactWidth = exactWidthIn;
    }
    void setWrongDirSpace(frCoord in) {
      wrongDirSpacing = true;
      wrongDirSpace = in;
    }
    void setWithinConstraint(const std::shared_ptr<frLef58SpacingEndOfLineWithinConstraint> &in) {
      withinConstraint = in;
    }
    // others
    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcLef58SpacingEndOfLineConstraint;
    }
  protected:
    frCoord                                                  eolSpace;
    frCoord                                                  eolWidth;
    bool                                                     exactWidth;
    bool                                                     wrongDirSpacing;
    frCoord                                                  wrongDirSpace;
    std::shared_ptr<frLef58SpacingEndOfLineWithinConstraint> withinConstraint;
  };
} // namespace fr
