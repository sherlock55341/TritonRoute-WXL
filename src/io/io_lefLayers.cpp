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
#include <algorithm>
#include <string_view>
#include <sstream>
#include <exception>

#include "global.h"
#include "io/io.h"
#include "db/tech/frConstraint.h"
#include "db/obj/frNode.h"

using namespace std;
using namespace fr;

namespace {
struct LayerProperty {
  string_view name;
  int (*parse)(void*, frLayer*, const string&);
};

// Read in file order so earlier class definitions are visible to spacing rules.
template <size_t N>
void readLayerProperties(lefiLayer& layer, void* data, frLayer* target,
                         const LayerProperty (&properties)[N], bool warnUnsupported) {
  for (int i = 0; i < layer.numProps(); ++i) {
    const string_view name = layer.propName(i);
    const auto* entry = find_if(begin(properties), end(properties),
                                [name](const auto& item) { return item.name == name; });
    if (entry != end(properties) && layer.propIsString(i)) {
      entry->parse(data, target, layer.propValue(i));
    } else if (warnUnsupported && name != "LEF58_ENCLOSUREEDGE" && name != "LEF58_ENCLOSURE" &&
               name != "LEF58_ENCLOSURETABLE") {
      cout << " Unsupported property name:     " << name << endl;
    }
  }
}

template <typename Rule>
Rule* registerRule(frTechObject& tech, unique_ptr<Rule> rule) {
  auto* borrowed = rule.get();
  unique_ptr<frConstraint> owned = std::move(rule);
  tech.addUConstraint(owned);
  return borrowed;
}

// The technology owns the rules. Each layer keeps the references used by routing.
void readRoutingDefaults(lefiLayer& layer, frLayer& target, frTechObject& tech) {
  target.setWidth(round(layer.width() * tech.getDBUPerUU()));
  if (layer.hasMinwidth()) {
    target.setMinWidth(round(layer.minwidth() * tech.getDBUPerUU()));
    if (target.getMinWidth() > target.getWidth()) {
      cout << "Warning: minWidth on layer " << layer.name()
           << " is larger than width, setting minWidth to width\n";
      target.setMinWidth(target.getWidth());
    }
  } else {
    target.setMinWidth(target.getWidth());
  }
  target.setMinWidthConstraint(registerRule(tech, make_unique<frMinWidthConstraint>(target.getMinWidth())));

  target.setType(frLayerTypeEnum::ROUTING);
  if (!strcmp(layer.direction(), "HORIZONTAL")) {
    target.setDir(frcHorzPrefRoutingDir);
  } else if (!strcmp(layer.direction(), "VERTICAL")) {
    target.setDir(frcVertPrefRoutingDir);
  }
  target.setPitch(round(layer.pitch() * tech.getDBUPerUU()));

  target.setRecheckConstraint(registerRule(tech, make_unique<frRecheckConstraint>()));

  target.setShortConstraint(registerRule(tech, make_unique<frShortConstraint>()));

  target.setOffGridConstraint(registerRule(tech, make_unique<frOffGridConstraint>()));

  target.setNonSufficientMetalConstraint(registerRule(tech, make_unique<frNonSufficientMetalConstraint>()));
}

void readShapeRules(lefiLayer& layer, frLayer& target, frTechObject& tech) {
  if (layer.hasArea()) {
    frCoord minArea = frCoord(round(layer.area() * tech.getDBUPerUU() * tech.getDBUPerUU()));
    unique_ptr<frConstraint> uCon = make_unique<frAreaConstraint>(minArea);
    auto rptr = static_cast<frAreaConstraint*>(uCon.get());
    tech.addUConstraint(uCon);
    target.setAreaConstraint(rptr);
  }

  if (layer.hasMinstep()) {
    if (layer.numMinstep() > 1) {
      std::cout << "ERROR: only one minStep rule should be defined for a given layer. Only the last one "
                   "is checked\n";
    }
    for (int i = 0; i < layer.numMinstep(); ++i) {
      unique_ptr<frConstraint> uCon = make_unique<frMinStepConstraint>();
      auto rptr = static_cast<frMinStepConstraint*>(uCon.get());
      if (layer.hasMinstepType(i)) {
        if (strcmp(layer.minstepType(i), "INSIDECORNER") == 0) {
          rptr->setInsideCorner(true);
          rptr->setOutsideCorner(false);
          rptr->setStep(false);
          rptr->setMinstepType(frMinstepTypeEnum::INSIDECORNER);
        } else if (strcmp(layer.minstepType(i), "OUTSIDECORNER") == 0) {
          rptr->setInsideCorner(false);
          rptr->setOutsideCorner(true);
          rptr->setStep(false);
          rptr->setMinstepType(frMinstepTypeEnum::OUTSIDECORNER);
        } else if (strcmp(layer.minstepType(i), "STEP") == 0) {
          rptr->setInsideCorner(false);
          rptr->setOutsideCorner(false);
          rptr->setStep(true);
          rptr->setMinstepType(frMinstepTypeEnum::STEP);
        }
      } else {
        rptr->setMinstepType(frMinstepTypeEnum::OUTSIDECORNER);
      }
      if (layer.hasMinstepLengthsum(i)) {
        rptr->setMaxLength(frCoord(layer.minstepLengthsum(i) * tech.getDBUPerUU()));
      }
      if (layer.hasMinstepMaxedges(i)) {
        rptr->setMaxEdges(layer.minstepMaxedges(i));
        rptr->setInsideCorner(true);
        rptr->setOutsideCorner(true);
        rptr->setStep(true);
        rptr->setMinstepType(frMinstepTypeEnum::UNKNOWN);
      }
      rptr->setMinStepLength(layer.minstep(i) * tech.getDBUPerUU());
      tech.addUConstraint(uCon);
      target.setMinStepConstraint(rptr);
    }
  }

  for (int i = 0; i < layer.numMinenclosedarea(); ++i) {
    frCoord minEnclosedArea =
        frCoord(round(layer.minenclosedarea(i) * tech.getDBUPerUU() * tech.getDBUPerUU()));

    if (layer.hasMinenclosedareaWidth(i)) {
      cout << "Warning: minEnclosedArea constraint with width is not supported, skipped\n";
      continue;
    }
    auto minEnclosedAreaConstraint = make_unique<frMinEnclosedAreaConstraint>(minEnclosedArea);

    target.addMinEnclosedAreaConstraint(minEnclosedAreaConstraint.get());
    unique_ptr<frConstraint> minEnclosedAreaTempPtr = std::move(minEnclosedAreaConstraint);
    tech.addUConstraint(minEnclosedAreaTempPtr);
  }
}

void readSpacingRules(lefiLayer& layer, frLayer& target, frTechObject& tech) {
  for (int i = 0; i < layer.numSpacing(); ++i) {
    frCoord minSpacing = frCoord(round(layer.spacing(i) * tech.getDBUPerUU()));
    if (layer.hasSpacingRange(i)) {
      cout << " WARNING: hasSpacing Range unsupported" << endl;
    } else if (layer.hasSpacingLengthThreshold(i)) {
      cout << " WARNING: hasSpacingLengthThreshold unsupported" << endl;
    } else if (layer.hasSpacingEndOfLine(i)) {
      unique_ptr<frConstraint> uCon = make_unique<frSpacingEndOfLineConstraint>();
      auto rptr = static_cast<frSpacingEndOfLineConstraint*>(uCon.get());
      frCoord eolWidth = frCoord(round(layer.spacingEolWidth(i) * tech.getDBUPerUU()));
      frCoord eolWithin = frCoord(round(layer.spacingEolWithin(i) * tech.getDBUPerUU()));
      rptr->setMinSpacing(minSpacing);
      rptr->setEolWidth(eolWidth);
      rptr->setEolWithin(eolWithin);
      if (layer.hasSpacingParellelEdge(i)) {
        frCoord parSpace = frCoord(round(layer.spacingParSpace(i) * tech.getDBUPerUU()));
        frCoord parWithin = frCoord(round(layer.spacingParWithin(i) * tech.getDBUPerUU()));
        rptr->setParSpace(parSpace);
        rptr->setParWithin(parWithin);
        rptr->setTwoEdges(layer.hasSpacingTwoEdges(i));
      }
      tech.addUConstraint(uCon);
      target.addEolSpacing(rptr);

    } else if (layer.hasSpacingSamenet(i)) {
      bool pgOnly = layer.hasSpacingSamenetPGonly(i);
      unique_ptr<frConstraint> uCon = make_unique<frSpacingSamenetConstraint>(minSpacing, pgOnly);
      auto rptr = uCon.get();
      tech.addUConstraint(uCon);
      if (target.hasSpacingSamenet()) {
        cout << "Warning: new SPACING SAMENET overrides old SPACING SAMENET rule" << endl;
      }
      target.setSpacingSamenet(static_cast<frSpacingSamenetConstraint*>(rptr));
    } else if (layer.hasSpacingNotchLength(i)) {
      cout << " WARNING: hasSpacingNotchLength unsupported" << endl;
    } else if (layer.hasSpacingEndOfNotchWidth(i)) {
      cout << " WARNING: hasSpacingEndOfNotchWidth unsupported" << endl;
    } else {  // min spacing

      frCollection<frCoord> rowVals(1, 0), colVals(1, 0);
      frCollection<frCollection<frCoord> > tblVals(1, {minSpacing});
      frString rowName("WIDTH"), colName("PARALLELRUNLENGTH");
      unique_ptr<frConstraint> uCon = make_unique<frSpacingTablePrlConstraint>(
          fr2DLookupTbl(rowName, rowVals, colName, colVals, tblVals));
      auto rptr = static_cast<frSpacingTablePrlConstraint*>(uCon.get());
      tech.addUConstraint(uCon);
      if (target.getMinSpacing()) {
        cout << "Warning: new SPACING overrides old SPACING rule" << endl;
      }
      target.setMinSpacing(rptr);
    }
  }
}

void readSpacingTables(lefiLayer& layer, frLayer& target, frTechObject& tech) {
  for (int i = 0; i < layer.numSpacingTable(); ++i) {
    std::shared_ptr<frSpacingTableConstraint> spacingTableConstraint;
    auto spTable = layer.spacingTable(i);
    if (spTable->isInfluence()) {
      cout << " WARNING: SPACINGTABLE INFLUENCE unsupported" << endl;
    } else if (spTable->isParallel()) {
      shared_ptr<fr2DLookupTbl<frCoord, frCoord, frCoord> > prlTbl;
      auto parallel = spTable->parallel();
      frCollection<frCoord> rowVals, colVals;
      frCollection<frCollection<frCoord> > tblVals;
      frCollection<frCoord> tblRowVals;
      frString rowName("WIDTH"), colName("PARALLELRUNLENGTH");
      for (int j = 0; j < parallel->numLength(); ++j) {
        frCoord prl = frCoord(round(parallel->length(j) * tech.getDBUPerUU()));
        colVals.push_back(prl);
      }
      for (int j = 0; j < parallel->numWidth(); ++j) {
        frCoord width = frCoord(round(parallel->width(j) * tech.getDBUPerUU()));
        rowVals.push_back(width);
        tblRowVals.clear();
        for (int k = 0; k < parallel->numLength(); ++k) {
          frCoord spacing = frCoord(round(parallel->widthSpacing(j, k) * tech.getDBUPerUU()));
          tblRowVals.push_back(spacing);
        }
        tblVals.push_back(tblRowVals);
      }
      prlTbl = make_shared<fr2DLookupTbl<frCoord, frCoord, frCoord> >(rowName, rowVals, colName, colVals,
                                                                      tblVals);
      spacingTableConstraint = make_shared<frSpacingTableConstraint>(prlTbl);
      tech.addConstraint(spacingTableConstraint);
      target.addConstraint(spacingTableConstraint);

      unique_ptr<frConstraint> uCon = make_unique<frSpacingTablePrlConstraint>(
          fr2DLookupTbl(rowName, rowVals, colName, colVals, tblVals));
      auto rptr = static_cast<frSpacingTablePrlConstraint*>(uCon.get());
      tech.addUConstraint(uCon);
      if (target.getMinSpacing()) {
        cout << "Warning: new SPACINGTABLE PARALLELRUNLENGTH overrides old SPACING rule" << endl;
      }
      target.setMinSpacing(rptr);
    } else {  // two width spacing rule
      auto tw = spTable->twoWidths();
      frCoord defaultPrl = -abs(frCoord(round(tw->widthSpacing(0, 0) * tech.getDBUPerUU())));
      frCollection<frSpacingTableTwRowType> rowVals, colVals;
      frCollection<frCollection<frCoord> > tblVals;
      frCollection<frCoord> tblRowVals;
      frString rowName("WIDTH1PRL"), colName("WIDTH2PRL");
      for (int j = 0; j < tw->numWidth(); ++j) {
        frCoord width = frCoord(round(tw->width(j) * tech.getDBUPerUU()));
        frCoord prl = defaultPrl;
        if (tw->hasWidthPRL(j)) {
          prl = frCoord(round(tw->widthPRL(j) * tech.getDBUPerUU()));
          defaultPrl = prl;
        } else {
        }
        colVals.push_back(frSpacingTableTwRowType(width, prl));
        rowVals.push_back(frSpacingTableTwRowType(width, prl));
        tblRowVals.clear();
        for (int k = 0; k < tw->numWidthSpacing(j); k++) {
          frCoord spacing = frCoord(round(tw->widthSpacing(j, k) * tech.getDBUPerUU()));
          tblRowVals.push_back(spacing);
        }
        tblVals.push_back(tblRowVals);
      }
      unique_ptr<frConstraint> uCon = make_unique<frSpacingTableTwConstraint>(
          fr2DLookupTbl(rowName, rowVals, colName, colVals, tblVals));
      auto rptr = static_cast<frSpacingTableTwConstraint*>(uCon.get());
      tech.addUConstraint(uCon);
      if (target.getMinSpacing()) {
        cout << "Warning: new SPACINGTABLE TWOWIDTHS overrides old SPACING rule" << endl;
      }
      target.setMinSpacing(rptr);
    }
  }
}

void readMinimumCuts(lefiLayer& layer, frLayer& target, frTechObject& tech) {
  for (int i = 0; i < layer.numMinimumcut(); i++) {
    double dbu = tech.getDBUPerUU();
    unique_ptr<frConstraint> uCon = make_unique<frMinimumcutConstraint>();
    auto rptr = static_cast<frMinimumcutConstraint*>(uCon.get());

    rptr->setNumCuts(layer.minimumcut(i));
    rptr->setWidth(frCoord(round(layer.minimumcutWidth(i) * dbu)));

    if (layer.hasMinimumcutWithin(i)) {
      rptr->setWithin(frCoord(round(layer.minimumcutWithin(i) * dbu)));
    }

    if (layer.hasMinimumcutConnection(i)) {
      if (strcmp(layer.minimumcutConnection(i), "FROMABOVE") == 0) {
        rptr->setConnection(frMinimumcutConnectionEnum::FROMABOVE);
      } else if (strcmp(layer.minimumcutConnection(i), "FROMBELOW") == 0) {
        rptr->setConnection(frMinimumcutConnectionEnum::FROMBELOW);
      } else {
        cout << "Error: layer minimumcut unsupporterd connection type" << endl;
        exit(1);
      }
    }

    // hasMinimumcutNumCuts actually outputs whether there is [LENGTH length WITHIN distance]
    if (layer.hasMinimumcutNumCuts(i)) {
      rptr->setLength(frCoord(round(layer.minimumcutLength(i) * dbu)),
                      frCoord(round(layer.minimumcutDistance(i) * dbu)));
    }

    tech.addUConstraint(uCon);
    target.addMinimumcutConstraint(rptr);
  }
}

void readCutSpacing(lefiLayer& layer, frLayer& target, frTechObject& tech) {
  auto shortConstraint = make_shared<frShortConstraint>();
  tech.addConstraint(shortConstraint);
  target.addConstraint(shortConstraint);
  target.setShortConstraint(shortConstraint.get());

  for (int i = 0; i < layer.numSpacing(); ++i) {
    std::shared_ptr<frCutSpacingConstraint> cutSpacingConstraint;
    frCoord cutArea = frCoord(round(layer.spacingArea(i) * tech.getDBUPerUU()));
    frCoord cutSpacing = frCoord(round(layer.spacing(i) * tech.getDBUPerUU()));
    bool centerToCenter = layer.hasSpacingCenterToCenter(i);
    bool sameNet = layer.hasSpacingSamenet(i);
    bool stack = layer.hasSpacingLayerStack(i);
    bool exceptSamePGNet = layer.hasSpacingSamenetPGonly(i);
    bool parallelOverlap = layer.hasSpacingParallelOverlap(i);
    frString secondLayerName = layer.hasSpacingName(i) ? string(layer.spacingName(i)) : string("");
    int adjacentCuts = layer.spacingAdjacentCuts(i);
    frCoord cutWithin = frCoord(round(layer.spacingAdjacentWithin(i) * tech.getDBUPerUU()));

    cutArea = (cutArea == 0) ? -1 : cutArea;
    cutWithin = (cutWithin == 0) ? -1 : cutWithin;
    adjacentCuts = (adjacentCuts == 0) ? -1 : adjacentCuts;

    if (cutWithin != -1 && cutWithin < cutSpacing) {
      cout << "Warning: cutWithin is smaller than cutSpacing for ADJACENTCUTS on layer " << layer.name()
           << ", please check your rule definition\n";
    }

    cutSpacingConstraint = make_shared<frCutSpacingConstraint>(
        cutSpacing, centerToCenter, sameNet, secondLayerName, stack, adjacentCuts, cutWithin,
        exceptSamePGNet, parallelOverlap, cutArea);

    tech.addConstraint(cutSpacingConstraint);
    target.addConstraint(cutSpacingConstraint);
    target.addCutSpacingConstraint(cutSpacingConstraint.get());
  }
}
}  // namespace

int io::Parser::getLefLayers(lefrCallbackType_e type, lefiLayer* layer, lefiUserData data) {
  if (type != lefrLayerCbkType) {
    cout << "Type is not lefrLayerCbkType!" << endl;
    exit(1);
  }
  auto uLayer = make_unique<frLayer>();
  auto tmpLayer = uLayer.get();

  auto& parser = *static_cast<io::Parser*>(data);
  auto addDefaultLayer = [&](const char* name, frLayerTypeEnum layerType) {
    auto newLayer = make_unique<frLayer>();
    newLayer->setLayerNum(parser.readLayerCnt++);
    newLayer->setName(name);
    newLayer->setType(layerType);
    parser.tech->addLayer(newLayer);
  };

  const string_view layerType = layer->type();
  if (layerType == "ROUTING") {
    if (parser.readLayerCnt == 0) {
      addDefaultLayer("FR_MASTERSLICE", frLayerTypeEnum::MASTERSLICE);
      addDefaultLayer("FR_VIA", frLayerTypeEnum::CUT);
    }
    tmpLayer->setLayerNum(parser.readLayerCnt++);
    tmpLayer->setName(layer->name());
    parser.tech->addLayer(uLayer);

    readRoutingDefaults(*layer, *tmpLayer, *parser.tech);
    static constexpr LayerProperty routingProperties[] = {
        {"LEF58_CORNERSPACING", getLef58CornerSpacing},
        {"LEF57_SPACING", getLef58Spacing},
        {"LEF58_SPACING", getLef58Spacing},
        {"LEF58_SPACINGTABLE", getLef58SpacingTable},
        {"LEF58_RIGHTWAYONGRIDONLY", getLef58RightWayOnGridOnly},
        {"LEF58_RECTONLY", getLef58RectOnly},
        {"LEF58_MINSTEP", getLef58MinStep},
    };
    readLayerProperties(*layer, data, tmpLayer, routingProperties, false);

    readShapeRules(*layer, *tmpLayer, *parser.tech);
    readSpacingRules(*layer, *tmpLayer, *parser.tech);
    readSpacingTables(*layer, *tmpLayer, *parser.tech);
    readMinimumCuts(*layer, *tmpLayer, *parser.tech);
  } else if (layerType == "CUT") {
    if (parser.readLayerCnt == 0) {
      addDefaultLayer("FR_MASTERSLICE", frLayerTypeEnum::MASTERSLICE);
    }
    tmpLayer->setLayerNum(parser.readLayerCnt++);
    tmpLayer->setName(layer->name());
    tmpLayer->setType(frLayerTypeEnum::CUT);
    parser.tech->addLayer(uLayer);

    readCutSpacing(*layer, *tmpLayer, *parser.tech);
    static constexpr LayerProperty cutProperties[] = {
        {"LEF58_CUTCLASS", getLef58CutClass},
        {"LEF58_SPACING", getLef58CutSpacing},
        {"LEF58_SPACINGTABLE", getLef58CutSpacingTable},
    };
    readLayerProperties(*layer, data, tmpLayer, cutProperties, true);
  }
  return 0;
}
