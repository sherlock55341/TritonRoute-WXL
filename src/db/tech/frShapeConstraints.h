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
  class frRecheckConstraint : public frConstraint {
  public:
    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcRecheckConstraint;
    }
  };

  // short

  class frShortConstraint : public frConstraint {
  public:
    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcShortConstraint;
    }
  };

  // NSMetal
  class frNonSufficientMetalConstraint : public frConstraint {
  public:
    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcNonSufficientMetalConstraint;
    }
  };

  // offGrid
  class frOffGridConstraint : public frConstraint {
  public:
    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcOffGridConstraint;
    }
  };

  // minHole
  class frMinEnclosedAreaConstraint : public frConstraint {
  public:
    // constructor
    frMinEnclosedAreaConstraint() : area(-1), width(-1) {}
    frMinEnclosedAreaConstraint(frCoord areaIn) : area(areaIn), width(-1) {}
    // getter
    frCoord getArea() const {
      return area;
    }
    bool hasWidth() const {
      return (width != -1);
    }
    frCoord getWidth() const {
      return width;
    }
    // setter
    void setArea(frCoord &areaIn) {
      area = areaIn;
    }
    void setWidth(frCoord &widthIn) {
      width = widthIn;
    }

    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcMinEnclosedAreaConstraint;
    }

  protected:
    frCoord area, width;
  };

  // LEF58_MINSTEP (currently only implement GF14 related API)
  class frLef58MinStepConstraint : public frConstraint {
  public:
    // constructor
    frLef58MinStepConstraint() : minStepLength(-1), insideCorner(false), outsideCorner(false), step(false), maxLength(-1),
                                 maxEdges(-1), minAdjLength(-1), convexCorner(false), exceptWithin(-1),
                                 concaveCorner(false), threeConcaveCorners(false), width(-1), minAdjLength2(-1),
                                 minBetweenLength(-1), exceptSameCorners(false), eolWidth(-1), concaveCorners(false) {}
    // getter
    frCoord getMinStepLength() const {
      return minStepLength;
    }
    bool hasMaxEdges() const {
      return (maxEdges != -1);
    }
    int getMaxEdges() const {
      return maxEdges;
    }
    bool hasMinAdjacentLength() const {
      return (minAdjLength != -1);
    }
    frCoord getMinAdjacentLength() const {
      return minAdjLength;
    }
    bool hasEolWidth() const {
      return (eolWidth != -1);
    }
    frCoord getEolWidth() const {
      return eolWidth;
    }

    // setter
    void setMinStepLength(frCoord in) {
      minStepLength = in;
    }
    void setMaxEdges(int in) {
      maxEdges = in;
    }
    void setMinAdjacentLength(frCoord in) {
      minAdjLength = in;
    }
    void setEolWidth(frCoord in) {
      eolWidth = in;
    }

    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcLef58MinStepConstraint;
    }

  protected:
    frCoord minStepLength;
    bool insideCorner;
    bool outsideCorner;
    bool step;
    frCoord maxLength;
    int maxEdges;
    frCoord minAdjLength;
    bool convexCorner;
    frCoord exceptWithin;
    bool concaveCorner;
    bool threeConcaveCorners;
    frCoord width;
    frCoord minAdjLength2;
    frCoord minBetweenLength;
    bool exceptSameCorners;
    frCoord eolWidth;
    bool concaveCorners;
  };

  // minStep
  class frMinStepConstraint : public frConstraint {
  public:
    // constructor
    frMinStepConstraint() : minStepLength(-1),
                            minstepType(frMinstepTypeEnum::UNKNOWN),
                            maxLength(-1),
                            insideCorner(false),
                            outsideCorner(true),
                            step(false),
                            maxEdges(-1) {}
    // getter
    frCoord getMinStepLength() const {
      return minStepLength;
    }
    bool hasMaxLength() const {
      return (maxLength != -1);
    }
    frCoord getMaxLength() const {
      return maxLength;
    }
    bool hasMinstepType() const {
      return minstepType != frMinstepTypeEnum::UNKNOWN;
    }
    frMinstepTypeEnum getMinstepType() const {
      return minstepType;
    }
    bool hasInsideCorner() const {
      return insideCorner;
    }
    bool hasOutsideCorner() const {
      return outsideCorner;
    }
    bool hasStep() const {
      return step;
    }
    bool hasMaxEdges() const {
      return (maxEdges != -1);
    }
    int getMaxEdges() const {
      return maxEdges;
    }
    // setter
    void setMinstepType(frMinstepTypeEnum in) {
      minstepType = in;
    }
    void setInsideCorner(bool in) {
      insideCorner = in;
    }
    void setOutsideCorner(bool in) {
      outsideCorner = in;
    }
    void setStep(bool in) {
      step = in;
    }
    void setMinStepLength(frCoord in) {
      minStepLength = in;
    }
    void setMaxLength(frCoord in) {
      maxLength = in;
    }
    void setMaxEdges(int in) {
      maxEdges = in;
    }

    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcMinStepConstraint;
    }

  protected:
    frCoord minStepLength;
    frMinstepTypeEnum minstepType;
    frCoord maxLength;
    bool insideCorner;
    bool outsideCorner;
    bool step;
    int maxEdges;
  };

  // minimumcut
  class frMinimumcutConstraint: public frConstraint {
  public:
    frMinimumcutConstraint(): numCuts(-1), width(-1), cutDistance(-1),
                              connection(frMinimumcutConnectionEnum::UNKNOWN),
                              length(-1), distance(-1) {}
    // getters
    int getNumCuts() const {
      return numCuts;
    }
    frCoord getWidth() const {
      return width;
    }
    bool hasWithin() const {
      return !(cutDistance == -1);
    }
    frCoord getCutDistance() const {
      return cutDistance;
    }
    bool hasConnection() const {
      return !(connection == frMinimumcutConnectionEnum::UNKNOWN);
    }
    frMinimumcutConnectionEnum getConnection() const {
      return connection;
    }
    bool hasLength() const {
      return !(length == -1);
    }
    frCoord getLength() const {
      return length;
    }
    frCoord getDistance() const {
      return distance;
    }
    // setters
    void setNumCuts(int in) {
      numCuts = in;
    }
    void setWidth(frCoord in) {
      width = in;
    }
    void setWithin(frCoord in) {
      cutDistance = in;
    }
    void setConnection(frMinimumcutConnectionEnum in) {
      connection = in;
    }
    void setLength(frCoord in1, frCoord in2) {
      length = in1;
      distance = in2;
    }
    // others
    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcMinimumcutConstraint;
    }
  protected:
    int                        numCuts;
    frCoord                    width;
    frCoord                    cutDistance;
    frMinimumcutConnectionEnum connection;
    frCoord                    length;
    frCoord                    distance;
  };

  // minArea

  class frAreaConstraint : public frConstraint {
  public:
    // constructor
    frAreaConstraint(frCoord minAreaIn) {
      minArea = minAreaIn;
    }
    // getter
    frCoord getMinArea() {
      return minArea;
    }
    // setter
    void setMinArea(frCoord &minAreaIn) {
      minArea = minAreaIn;
    }

    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcAreaConstraint;
    }
  protected:
    frCoord minArea;
  };

  // minWidth
  class frMinWidthConstraint: public frConstraint {
  public:
    // constructor
    frMinWidthConstraint(frCoord minWidthIn) {
      minWidth = minWidthIn;
    }
    // getter
    frCoord getMinWidth() {
      return minWidth;
    }
    // setter
    void set(frCoord &minWidthIn) {
      minWidth = minWidthIn;
    }

    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcMinWidthConstraint;
    }
  protected:
    frCoord minWidth;
  };

  class frLef58RectOnlyConstraint : public frConstraint {
  public:
    // constructor
    frLef58RectOnlyConstraint(bool exceptNonCorePinsIn = false) : exceptNonCorePins(exceptNonCorePinsIn) {

    }
    // getter
    bool isExceptNonCorePinsIn() {
      return exceptNonCorePins;
    }
    // setter
    void setExceptNonCorePins(bool exceptNonCorePinsIn) {
      exceptNonCorePins = exceptNonCorePinsIn;
    }

    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcLef58RectOnlyConstraint;
    }
  protected:
    bool exceptNonCorePins;
  };

  class frLef58RightWayOnGridOnlyConstraint : public frConstraint {
  public:
    // constructor
    frLef58RightWayOnGridOnlyConstraint(bool checkMaskIn = false) : checkMask(checkMaskIn) {

    }
    // getter
    bool isCheckMask() {
      return checkMask;
    }
    // setter
    void setCheckMask(bool checkMaskIn) {
      checkMask = checkMaskIn;
    }

    frConstraintTypeEnum typeId() const override {
      return frConstraintTypeEnum::frcLef58RightWayOnGridOnlyConstraint;
    }
  protected:
    bool checkMask;
  };
} // namespace fr
