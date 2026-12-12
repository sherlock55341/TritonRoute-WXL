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
  enum class frLef58CornerSpacingExceptionEnum {
    NONE,
    EXCEPTSAMENET,
    EXCEPTSAMEMETAL
  };

  class frLef58CornerSpacingSpacingConstraint;

  // LEF58_CORNERSPACING (new)
  class frLef58CornerSpacingConstraint : public frConstraint {
  public:
    // constructor
    frLef58CornerSpacingConstraint(const fr1DLookupTbl<frCoord, std::pair<frCoord, frCoord> > &tblIn) :
                                       cornerType(frCornerTypeEnum::UNKNOWN), sameMask(false), within(-1),
                                       eolWidth(-1), length(-1), edgeLength(false), includeLShape(false),
                                       minLength(-1), exceptNotch(false), notchLength(-1), exceptSameNet(false),
                                       exceptSameMetal(false), tbl(tblIn), sameXY(false) {}

    // getters
    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcLef58CornerSpacingConstraint;
    }
    frCornerTypeEnum getCornerType() const {
      return cornerType;
    }
    bool getSameMask() const {
      return sameMask;
    }
    bool hasCornerOnly() const {
      return (within != -1);
    }
    frCoord getWithin() const {
      return within;
    }
    bool hasExceptEol() const {
      return (eolWidth != -1);
    }
    frCoord getEolWidth() const {
      return eolWidth;
    }
    bool hasExceptJogLength() const {
      return (minLength != -1);
    }
    frCoord getLength() const {
      return length;
    }
    bool hasEdgeLength() const {
      return edgeLength;
    }
    bool getEdgeLength() const {
      return edgeLength;
    }
    bool hasIncludeLShape() const {
      return includeLShape;
    }
    bool getIncludeLShape() const {
      return includeLShape;
    }
    frCoord getMinLength() const {
      return minLength;
    }
    bool hasExceptNotch() const {
      return exceptNotch;
    }
    bool getExceptNotch() const {
      return exceptNotch;
    }
    frCoord getNotchLength() const {
      return notchLength;
    }
    bool hasExceptSameNet() const {
      return exceptSameNet;
    }
    bool getExceptSameNet() const {
      return exceptSameNet;
    }
    bool hasExceptSameMetal() const {
      return exceptSameMetal;
    }
    bool getExceptSameMetal() const {
      return exceptSameMetal;
    }
    frCoord find(frCoord width, bool isHorizontal = true) const {
      return (isHorizontal ? tbl.find(width).first : tbl.find(width).second);
    }
    frCoord findMin() const {
      return std::min(tbl.findMin().first, tbl.findMin().second);
    }
    frCoord findMax() const {
      return std::max(tbl.findMax().first, tbl.findMax().second);
    }
    frCoord findMax(bool isHorz) const {
      return (isHorz ? tbl.findMax().first : tbl.findMax().second);
    }
    bool hasSameXY() const {
      return sameXY;
    }
    bool getSameXY() const {
      return sameXY;
    }

    // setters
    void setCornerType(const frCornerTypeEnum &in) {
      cornerType = in;
    }
    void setSameMask(const bool &in) {
      sameMask = in;
    }
    void setWithin(const frCoord &in) {
      within = in;
    }
    void setEolWidth(const frCoord &in) {
      eolWidth = in;
    }
    void setLength(const frCoord &in) {
      length = in;
    }
    void setEdgeLength(const bool &in) {
      edgeLength = in;
    }
    void setIncludeLShape(const bool &in) {
      includeLShape = in;
    }
    void setMinLength(const frCoord &in) {
      minLength = in;
    }
    void setExceptNotch(const bool &in) {
      exceptNotch = in;
    }
    void setExceptNotchLength(const frCoord &in) {
      notchLength = in;
    }
    void setExceptSameNet(const bool &in) {
      exceptSameNet = in;
    }
    void setExceptSameMetal(const bool &in) {
      exceptSameMetal = in;
    }
    void setLookupTbl(const fr1DLookupTbl<frCoord, std::pair<frCoord, frCoord> > &in) {
      tbl = in;
    }
    void setSameXY(const bool &in) {
      sameXY = in;
    }

  protected:
    frCornerTypeEnum cornerType;
    bool sameMask;
    frCoord within;
    frCoord eolWidth;
    frCoord length;
    bool edgeLength;
    bool includeLShape;
    frCoord minLength;
    bool exceptNotch;
    frCoord notchLength;
    bool exceptSameNet;
    bool exceptSameMetal;
    fr1DLookupTbl<frCoord, std::pair<frCoord, frCoord> > tbl; // horz / vert spacing
    bool sameXY; // indicate whether horz spacing == vert spacing // for write LEF some day
  };


  class frLef58CornerSpacingSpacingConstraint : public frConstraint {
  public:
    // constructor
    frLef58CornerSpacingSpacingConstraint(frCoord &widthIn)
      : width(widthIn)
    {}
    // getter
    frCoord getWidth() {
      return width;
    }
    // setter
    void setWidth(frCoord &widthIn) {
      width = widthIn;
    }

    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcLef58CornerSpacingSpacingConstraint;
    }
  protected:
    frCoord width;
  };

  class frLef58CornerSpacingSpacing1DConstraint : public frLef58CornerSpacingSpacingConstraint {
  public:
    // constructor
    frLef58CornerSpacingSpacing1DConstraint(frCoord widthIn, frCoord spacingIn)
      : frLef58CornerSpacingSpacingConstraint(widthIn), spacing(spacingIn)
    {}
    // getter
    frCoord getSpacing() {
      return spacing;
    }
    // setter
    void setSpacing(frCoord &spacingIn) {
      spacing = spacingIn;
    }

    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcLef58CornerSpacingSpacing1DConstraint;
    }

  protected:
    frCoord spacing = -1;
  };

  class frLef58CornerSpacingSpacing2DConstraint : public frLef58CornerSpacingSpacingConstraint {
  public:
    // constructor
    frLef58CornerSpacingSpacing2DConstraint(frCoord widthIn, frCoord horizontalSpacingIn, frCoord verticalSpacingIn)
      : frLef58CornerSpacingSpacingConstraint(widthIn), horizontalSpacing(horizontalSpacingIn), verticalSpacing(verticalSpacingIn)
    {}
    // getter
    frCoord getHorizontalSpacing() {
      return horizontalSpacing;
    }
    frCoord getVerticalSpacing() {
      return verticalSpacing;
    }
    // setter
    void setHorizontalSpacing(frCoord &horizontalSpacingIn) {
      horizontalSpacing = horizontalSpacingIn;
    }
    void setVerticalSpacing(frCoord &verticalSpacingIn) {
      verticalSpacing = verticalSpacingIn;
    }

    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcLef58CornerSpacingSpacing2DConstraint;
    }
  protected:
    frCoord horizontalSpacing = -1, verticalSpacing = -1;
  };
} // namespace fr
