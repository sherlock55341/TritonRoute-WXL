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

#ifndef _FR_FLEXGC_H_
#define _FR_FLEXGC_H_

#include <algorithm>
#include <memory>
#include <vector>
#include "frDesign.h"
#include "db/gcObj/gcNet.h"
#include "dr/FlexDR.h"

namespace fr {
  class FlexGCWorker;
  class FlexGCWorkerRegionQuery {
  public:
      FlexGCWorkerRegionQuery(FlexGCWorker* in): gcWorker(in) {}
      FlexGCWorker* getGCWorker() const {
        return gcWorker;
      }
      void addPolygonEdge(gcSegment* edge);
      void addPolygonEdge(gcSegment* edge, std::vector<std::vector<std::pair<segment_t, gcSegment*> > > &allShapes);
      void addMaxRectangle(gcRect* rect);
      void addMaxRectangle(gcRect* rect, std::vector<std::vector<rq_rptr_value_t<gcRect> > > &allShapes);
      void removePolygonEdge(gcSegment* connFig);
      void removeMaxRectangle(gcRect* connFig);
      void queryPolygonEdge(const box_t &box, frLayerNum layerNum, std::vector<std::pair<segment_t, gcSegment*> > &result);
      void queryPolygonEdge(const frBox &box, frLayerNum layerNum, std::vector<std::pair<segment_t, gcSegment*> > &result);
      void queryMaxRectangle(const box_t &box, frLayerNum layerNum, std::vector<rq_rptr_value_t<gcRect> > &result);
      void queryMaxRectangle(const frBox &box, frLayerNum layerNum, std::vector<rq_rptr_value_t<gcRect> > &result);
      void queryMaxRectangle(const gtl::rectangle_data<frCoord> &box, frLayerNum layerNum, std::vector<rq_rptr_value_t<gcRect> > &result);
      void init(int numLayers);
      void addToRegionQuery(gcNet* net);
      void removeFromRegionQuery(gcNet* net);
  protected:
      FlexGCWorker* gcWorker;
      std::vector<bgi::rtree<std::pair<segment_t, gcSegment*>, bgi::quadratic<16> > > polygon_edges; // merged
      std::vector<bgi::rtree<rq_rptr_value_t<gcRect>,          bgi::quadratic<16> > > max_rectangles; // merged
  };

  class drConnFig;
  class drNet;
  class FlexGCWorker {
  public:
    // constructors
    FlexGCWorker(frDesign* designIn, FlexDRWorker* drWorkerIn = nullptr): design(designIn), drWorker(drWorkerIn), 
                 extBox(), drcBox(), owner2nets(), nets(), markers(), mapMarkers(), pwires(), rq(this), printMarker(false), modifiedDRNets(),
                 modifiedOwners(), modifiedOwnersSet(),
                 targetNet(nullptr), minLayerNum(std::numeric_limits<frLayerNum>::min()), maxLayerNum(std::numeric_limits<frLayerNum>::max()),
                 targetObj(nullptr), ignoreDB(false), ignoreMinArea(false), surgicalFixEnabled(false) {}
    // setters
    void setExtBox(const frBox &in) {
      extBox.set(in);
    }
    void setDrcBox(const frBox &in) {
      drcBox.set(in);
    }
    gcNet* addNet(frBlockObject* owner = nullptr) {
      auto uNet = std::make_unique<gcNet>(design->getTech()->getLayers().size());
      auto net = uNet.get();
      net->setOwner(owner);
      nets.push_back(std::move(uNet));
      owner2nets[owner] = net;
      return net;
    }
    bool addMarker(std::unique_ptr<frMarker> &in) {
      frBox bbox;
      in->getBBox(bbox);
      auto layerNum = in->getLayerNum();
      auto con = in->getConstraint();
      std::vector<frBlockObject*> srcs(2, nullptr);
      int i = 0;
      for (auto &src: in->getSrcs()) {
        srcs.at(i) = src;
        i++;
      }
      if (mapMarkers.find(std::make_tuple(bbox, layerNum, con, srcs[0], srcs[1])) != mapMarkers.end()) {
        return false;
      }
      if (mapMarkers.find(std::make_tuple(bbox, layerNum, con, srcs[1], srcs[0])) != mapMarkers.end()) {
        return false;
      }
      mapMarkers[std::make_tuple(bbox, layerNum, con, srcs[0], srcs[1])] = in.get();
      markers.push_back(std::move(in));
      return true;
    }
    void clearMarkers() {
      mapMarkers.clear();
      markers.clear();
    }
    bool setTargetNet(frBlockObject* in) {
      if (owner2nets.find(in) != owner2nets.end()) {
        targetNet = owner2nets[in];
        return true;
      } else {
        return false;
      }
    }
    gcNet* getTargetNet(frBlockObject* in) {
      if (owner2nets.find(in) != owner2nets.end()) {
        return owner2nets[in];
      } else {
        return nullptr;
      }
    }
    void resetTargetNet() {
      targetNet = nullptr;
    }
    void setTargetObj(frBlockObject* in) {
      targetObj = in;
    }
    void setIgnoreDB() {
      ignoreDB = true;
    }
    void setIgnoreMinArea() {
      ignoreMinArea = true;
    }
    void setEnableSurgicalFix(bool in) {
      surgicalFixEnabled = in;
    }
    void addPAObj(frConnFig* obj, frBlockObject* owner);
    // getters
    frDesign* getDesign() const {
      return design;
    }
    FlexDRWorker* getDRWorker() const {
      return drWorker;
    }
    void getExtBox(frBox &in) const {
      in.set(extBox);
    }
    const frBox& getExtBox() const {
      return extBox;
    }
    void getDrcBox(frBox &in) const {
      in.set(drcBox);
    }
    const frBox& getDrcBox() const {
      return drcBox;
    }
    const std::vector<std::unique_ptr<frMarker> >& getMarkers() const {
      return markers;
    }
    const std::vector<std::unique_ptr<drPatchWire> >& getPWires() const {
      return pwires;
    }
    frRegionQuery* getRegionQuery() const {
      return design->getRegionQuery();
    }
    FlexGCWorkerRegionQuery& getWorkerRegionQuery() {
      return rq;
    }
    std::vector<std::unique_ptr<gcNet> >& getNets() {
      return nets;
    }
    // others
    void init();
    int  main();
    void end();
    int  test();
    // initialization from FlexPA, initPA0 --> addPAObj --> initPA1
    void initPA0();
    void initPA1();
    void resetPAOwner(frBlockObject* owner);
    void initPA2();
    void updateDRNet(drNet* net);

  protected:
    frDesign*                            design;
    FlexDRWorker*                        drWorker;

    frBox                                extBox;
    frBox                                drcBox;

    std::map<frBlockObject*, gcNet*>     owner2nets; // no order is assumed
    std::vector<std::unique_ptr<gcNet> > nets;

    std::vector<std::unique_ptr<frMarker> > markers;
    std::map<std::tuple<frBox, frLayerNum, frConstraint*, frBlockObject*, frBlockObject*>, frMarker*> mapMarkers;
    std::vector<std::unique_ptr<drPatchWire> > pwires;

    FlexGCWorkerRegionQuery              rq;
    bool                                 printMarker;

    // temps
    std::vector<drNet*>                  modifiedDRNets;
    std::vector<frBlockObject*>          modifiedOwners;
    std::set<frBlockObject*>             modifiedOwnersSet;

    // parameters
    gcNet*                               targetNet;
    frLayerNum                           minLayerNum;
    frLayerNum                           maxLayerNum;

    // for pin prep
    frBlockObject*                       targetObj;
    bool                                 ignoreDB;
    bool                                 ignoreMinArea;
    bool                                 surgicalFixEnabled;

    // init
    gcNet* getNet(frBlockObject* obj);
    void initObj(const frBox &box, frLayerNum layerNum, frBlockObject* obj, bool isFixed);
    void initDRObj(drConnFig* obj, gcNet* currNet = nullptr);
    void initDesign();
    bool initDesign_skipObj(frBlockObject* obj);
    void initDRWorker();
    void initNets();
    void initNet(gcNet* net);
    void buildPinPolygons(gcNet* net);
    void buildPinEdges(gcNet* net);
    void collectFixedEdges(gcNet* net, std::vector<std::set<std::pair<frPoint, frPoint> > > &fixedPolygonEdges);
    void buildPinCorners(gcNet* net);
    void buildPolygonCorners(gcNet* net, gcPin* pin);
    void buildMaxRectangles(gcNet* net);
    void collectFixedRectangles(gcNet* net, std::vector<std::set<std::pair<frPoint, frPoint> > > &fixedMaxRectangles);
    void addMaxRectangle(gcNet* net, gcPin* pin, const gtl::rectangle_data<frCoord>& rect, frLayerNum i,
                         const std::vector<std::set<std::pair<frPoint, frPoint> > > &fixedMaxRectangles);

    void initRegionQuery();

    // update
    void updateGCWorker();

    using RectangleHits = std::vector<rq_rptr_value_t<gcRect>>;
    template <typename Visit>
    void forEachSpacingRectangle(frLayerTypeEnum type, Visit visit) {
      auto *tech = getDesign()->getTech();
      const auto first = std::max(tech->getBottomLayerNum(), minLayerNum);
      const auto last = std::min(tech->getTopLayerNum(), maxLayerNum);
      for (auto layer = first; layer <= last; ++layer) {
        if (tech->getLayer(layer)->getType() != type) {
          continue;
        }
        auto visitNet = [&](const gcNet &net) {
          for (const auto &pin: net.getPins(layer)) {
            for (const auto &rect: pin->getMaxRectangles()) {
              visit(rect.get());
            }
          }
        };
        if (targetNet) {
          visitNet(*targetNet);
        } else {
          for (const auto &net: getNets()) {
            visitNet(*net);
          }
        }
      }
    }

    void checkMetalSpacing();
    frCoord checkMetalSpacing_getMaxSpcVal(frLayerNum layerNum);
    void myBloat(const gtl::rectangle_data<frCoord> &rect, frCoord val, box_t &box);
    void checkMetalSpacing_main(gcRect* rect, RectangleHits &hits);
    void checkMetalSpacing_main(gcRect* rect1, gcRect* rect2);
    void checkMetalSpacing_short(gcRect* rect1, gcRect* rect2, const gtl::rectangle_data<frCoord> &markerRect);
    bool skipObstructionPinShort(gcRect* rect1, gcRect* rect2, const gtl::rectangle_data<frCoord> &markerRect);
    frCoord requiredParallelSpacing(gcRect* rect1, gcRect* rect2, frCoord prl);
    bool hasParallelPolygonEdge(gcRect* rect1, gcRect* rect2, const gtl::rectangle_data<frCoord> &markerRect, int type, frCoord prl);
    void checkMetalSpacing_prl(gcRect* rect1, gcRect* rect2, const gtl::rectangle_data<frCoord> &markerRect, frCoord prl, frCoord distX, frCoord distY);
    box_t getCornerQueryBox(gcCorner* corner, frCoord &maxSpcValX, frCoord &maxSpcValY);
    void checkMetalCornerSpacing();
    void getMaxCornerSpacing(frLayerNum layerNum, frCoord &maxSpcValX, frCoord &maxSpcValY);
    
    void checkCornerSpacing(gcCorner* corner);
    void checkCornerSpacing(gcCorner* corner, gcRect* rect, frLef58CornerSpacingConstraint* con);
    void checkCornerSpacing(gcCorner* corner, gcSegment* seg, frLef58CornerSpacingConstraint* con);

    void checkMetalShape();
    void checkPinShape(gcPin* pin);
    void checkMinWidth(const gtl::rectangle_data<frCoord> &rect, frLayerNum layerNum, gcNet* net, bool isH);
    void checkOffGrid(gcPin* pin);
    void checkMinEnclosedArea(gcPin* pin);
    void checkMinStep(gcPin* pin);
    void reportMinStep(const frBox &markerBox, frLayerNum layerNum, gcNet* net, frMinStepConstraint* con,
                       bool hasInsideCorner, bool hasOutsideCorner, bool hasStep,
                       int currEdges, frCoord currLength, bool hasRoute);
    void checkRectOnly(gcPin* pin);
    void checkMinArea(gcPin* pin);

    void checkMetalEndOfLine();
    void checkLineEnd(gcSegment* edge, frSpacingEndOfLineConstraint* con);
    bool isEndOfLine(gcSegment *edge, frSpacingEndOfLineConstraint *con);
    bool hasParallelEdge(gcSegment *edge, frSpacingEndOfLineConstraint *con, bool &hasRoute);
    bool hasParallelEdgeAtEnd(gcSegment *edge, frSpacingEndOfLineConstraint *con, bool isSegLow, bool &hasRoute);
    void getParallelEdgeQueryBox(gcSegment *edge, frSpacingEndOfLineConstraint *con,
                                 bool isSegLow, box_t &queryBox, gtl::rectangle_data<frCoord> &queryRect);
    void getParallelEdgeRect(gcSegment *edge, gtl::rectangle_data<frCoord> &rect);
    void checkNearbyLineEnds(gcSegment *edge, frSpacingEndOfLineConstraint *con, bool hasRoute);
    void getEndOfLineQueryBox(gcSegment *edge, frSpacingEndOfLineConstraint *con,
                              box_t &queryBox, gtl::rectangle_data<frCoord> &queryRect);
    void checkEndOfLinePair(gcSegment *edge1, gcSegment *edge2, frSpacingEndOfLineConstraint *con);

    void checkCutSpacing();
    void checkCutSpacing_main(gcRect* rect, RectangleHits &hits);
    void checkCutSpacing_main(gcRect* rect, frCutSpacingConstraint* con, RectangleHits &hits);
    bool checkCutSpacing_main_hasAdjCuts(gcRect* rect, frCutSpacingConstraint* con);
    frCoord checkCutSpacing_getMaxSpcVal(frCutSpacingConstraint* con);
    void checkCutSpacing_main(gcRect* ptr1, gcRect* ptr2, frCutSpacingConstraint* con);
    void checkCutSpacing_short(gcRect* rect1, gcRect* rect2, const gtl::rectangle_data<frCoord> &markerRect);
    void checkCutSpacing_spc(gcRect* rect1, gcRect* rect2, const gtl::rectangle_data<frCoord> &markerRect, frCutSpacingConstraint* con, frCoord prl);
    void checkCutSpacing_spc_diff_layer(gcRect* rect1, gcRect* rect2, const gtl::rectangle_data<frCoord> &markerRect, frCutSpacingConstraint* con);
    frCoord requiredLegacyCutSpacing(gcRect* ptr1, gcRect* ptr2, frCutSpacingConstraint* con);

    // LEF58
    void checkLef58CutSpacing_main(gcRect* rect);
    void checkLef58CutSpacing_main(gcRect* rect, frLef58CutSpacingConstraint* con, bool skipSameNet = false);
    void checkLef58CutSpacing_main(gcRect* rect1, gcRect* rect2, frLef58CutSpacingConstraint* con);
    void checkLayerCutSpacing(gcRect* rect1, gcRect* rect2, const gtl::rectangle_data<frCoord> &markerRect, frLef58CutSpacingConstraint* con);
    void checkAdjacentCutSpacing(gcRect* rect1, gcRect* rect2, const gtl::rectangle_data<frCoord> &markerRect, frLef58CutSpacingConstraint* con);
    bool hasAdjacentCuts(gcRect* rect, frLef58CutSpacingConstraint* con);
    bool hasTwoCuts(gcRect* rect1, gcRect* rect2, frLef58CutSpacingConstraint* con);
    bool meetsTwoCutThreshold(gcRect* rect, frLef58CutSpacingConstraint* con);
    frCoord requiredCutSpacing(gcRect* ptr1, gcRect* ptr2, frLef58CutSpacingConstraint* con);
    frCoord maxLef58CutSpacing(frLef58CutSpacingConstraint* con);
    void checkLef58MinStep(gcPin* pin);
    void checkNoBetweenEol(gcPin* pin, frLef58MinStepConstraint* con);

    // surgical fix
    void patchMetalShape();
    void patchMetalShape_helper();
  
    // utility
    bool isCornerOverlap(gcCorner* corner, const box_t &box);
    bool isCornerOverlap(gcCorner* corner, const gtl::rectangle_data<frCoord> &rect);
    bool isOppositeDir(gcCorner* corner, gcSegment* seg);
  };
}

#endif
