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
#include <fstream>
#include <sstream>
#include <exception>

#include "global.h"
#include "io/io.h"
#include "db/tech/frConstraint.h"
#include "db/obj/frNode.h"


using namespace std;
using namespace fr;

int io::Parser::getLefLayers(lefrCallbackType_e type, lefiLayer* layer, lefiUserData data) {
  // bool enableOutput = true;
  bool enableOutput = false;
  //bool enableDoubleCheck = true;
  //bool enableDoubleCheck = false;
  std::string masterSliceLayerName("FR_MASTERSLICE"); // default masterslice
  std::string viaLayerName("FR_VIA"); // default via above masterslice
  if (type != lefrLayerCbkType) {
    cout <<"Type is not lefrLayerCbkType!" <<endl;
    exit(1);
  }
  unique_ptr<frLayer> uLayer = make_unique<frLayer>();
  auto tmpLayer = uLayer.get();

  if (!strcmp(layer->type(), "ROUTING")) {
    // add default masterslice and via layers if LEF does not have one
    if (((io::Parser*)data)->readLayerCnt == 0) {
      unique_ptr<frLayer> uMSLayer = make_unique<frLayer>();
      auto tmpMSLayer = uMSLayer.get();
      tmpMSLayer->setLayerNum(((io::Parser*)data)->readLayerCnt++);
      tmpMSLayer->setName(masterSliceLayerName);
      ((io::Parser*)data)->tech->addLayer(uMSLayer);
      tmpMSLayer->setType(frLayerTypeEnum::MASTERSLICE);
      if (enableOutput) {
        cout <<"\n";
        cout <<"LAYER     " <<tmpMSLayer->getName() <<endl;
        cout <<"  TYPE      " <<"MASTERSLICE" <<endl;
        cout <<"  layerNum  " <<tmpMSLayer->getLayerNum() <<endl;
      }

      unique_ptr<frLayer> uCutLayer = make_unique<frLayer>();
      auto tmpCutLayer = uCutLayer.get();
      tmpCutLayer->setLayerNum(((io::Parser*)data)->readLayerCnt++);
      tmpCutLayer->setName(viaLayerName);
      ((io::Parser*)data)->tech->addLayer(uCutLayer);
      tmpCutLayer->setType(frLayerTypeEnum::CUT);
      if (enableOutput) {
        cout <<"\n";
        cout <<"LAYER     " <<tmpCutLayer->getName() <<endl;
        cout <<"  TYPE      " <<"CUT" <<endl;
        cout <<"  layerNum  " <<tmpCutLayer->getLayerNum() <<endl;
      }
    }
    if (enableOutput) {
        cout <<"\n";
      cout <<"LAYER "       <<layer->name() <<endl;
      cout <<"  TYPE      " <<layer->type() <<endl;
      cout <<"  DIRECTION " <<layer->direction() <<endl;
      //cout <<"  MINWIDTH  " <<layer->minwidth() <<endl;
      cout <<"  AREA      " <<layer->area() <<endl;
      cout <<"  WIDTH     " <<layer->width() <<endl;
      cout <<"  layerNum  " <<((io::Parser*)data)->readLayerCnt <<endl;
    }
    tmpLayer->setLayerNum(((io::Parser*)data)->readLayerCnt++);
    tmpLayer->setName(layer->name());
    ((io::Parser*)data)->tech->addLayer(uLayer);

    tmpLayer->setWidth(round(layer->width() * ((io::Parser*)data)->tech->getDBUPerUU()));
    if (layer->hasMinwidth()) {
      tmpLayer->setMinWidth(round(layer->minwidth() * ((io::Parser*)data)->tech->getDBUPerUU()));
      if (tmpLayer->getMinWidth() > tmpLayer->getWidth()) {
        cout << "Warning: minWidth on layer " << layer->name() << " is larger than width, setting minWidth to width\n";
        tmpLayer->setMinWidth(tmpLayer->getWidth());
      }
    } else {
      tmpLayer->setMinWidth(tmpLayer->getWidth());
    }
    // add minWidth constraint
    auto minWidthConstraint = make_unique<frMinWidthConstraint>(tmpLayer->getMinWidth());
    tmpLayer->setMinWidthConstraint(minWidthConstraint.get());
    unique_ptr<frConstraint> minWidthTempPtr = std::move(minWidthConstraint);
    ((io::Parser*)data)->tech->addUConstraint(minWidthTempPtr);
    //tmpLayer->addConstraint(minWidthConstraint);

    tmpLayer->setType(frLayerTypeEnum::ROUTING);
    //tmpLayer.idx        = ((FlexRoute*)data)->readLayerCnt;
    //tmpLayer.layerName  = layer->name();
    //tmpLayer.type       = layer->type();
    if (!strcmp(layer->direction(), "HORIZONTAL")) {
      tmpLayer->setDir(frcHorzPrefRoutingDir);
    } else if (!strcmp(layer->direction(), "VERTICAL")) {
      tmpLayer->setDir(frcVertPrefRoutingDir);
    }
    tmpLayer->setPitch(round(layer->pitch() * ((io::Parser*)data)->tech->getDBUPerUU()));

    // Add off grid rule for every layer
    auto recheckConstraint = make_unique<frRecheckConstraint>();
    tmpLayer->setRecheckConstraint(recheckConstraint.get());
    unique_ptr<frConstraint> recheckTempPtr = std::move(recheckConstraint);
    ((io::Parser*)data)->tech->addUConstraint(recheckTempPtr);

    // Add short rule for every layer
    auto shortConstraint = make_unique<frShortConstraint>();
    tmpLayer->setShortConstraint(shortConstraint.get());
    unique_ptr<frConstraint> shortTempPtr = std::move(shortConstraint);
    //std::cout << "add shortConstraint to layer " <<tmpLayer->getName() << "\n";
    ((io::Parser*)data)->tech->addUConstraint(shortTempPtr);
    //tmpLayer->addConstraint(shortConstraint);

    // Add off grid rule for every layer
    auto offGridConstraint = make_unique<frOffGridConstraint>();
    tmpLayer->setOffGridConstraint(offGridConstraint.get());
    unique_ptr<frConstraint> offGridTempPtr = std::move(offGridConstraint);
    ((io::Parser*)data)->tech->addUConstraint(offGridTempPtr);

    // Add nsmetal rule for every layer
    auto nsmetalConstraint = make_unique<frNonSufficientMetalConstraint>();
    tmpLayer->setNonSufficientMetalConstraint(nsmetalConstraint.get());
    unique_ptr<frConstraint> nsmetalTempPtr = std::move(nsmetalConstraint);
    //std::cout << "add shortConstraint to layer " <<tmpLayer->getName() << "\n";
    ((io::Parser*)data)->tech->addUConstraint(nsmetalTempPtr);
    //tmpLayer->addConstraint(shortConstraint);

    //cout <<"number of props " <<layer->numProps() <<endl;
    for (int i = 0; i < layer->numProps(); i++) {
      if (string(layer->propName(i)) == string("LEF58_PROTRUSIONWIDTH") ||
          // string(layer->propName(i)) == string("LEF58_MINSTEP") ||
          string(layer->propName(i)) == string("LEF58_ENCLOSURESPACING") ||
          string(layer->propName(i)) == string("LEF58_VOLTAGESPACING") ||
          string(layer->propName(i)) == string("LEF58_ANTENNAGATEPLUSDIFF") ||
          string(layer->propName(i)) == string("LEF58_ANTENNAGATEPWL") ||
          string(layer->propName(i)) == string("LEF58_ANTENNAGATEPWL") ||
          string(layer->propName(i)) == string("LEF58_FORBIDDENSPACING")
         ) {
        ;
      } else {
        //cout <<"name:     " <<layer->propName(i) <<endl;
        //cout <<"value:    " <<layer->propValue(i) <<endl;
        //cout <<"number:   " <<layer->propNumber(i) <<endl;
        //cout <<"type:     " <<layer->propType(i) <<endl;
        //cout <<"isNumber: " <<layer->propIsNumber(i) <<endl;
        //cout <<"isString: " <<layer->propIsString(i) <<endl;
        if (!strcmp(layer->propName(i), "LEF58_CORNERSPACING") && layer->propIsString(i)) {
         //cout <<"start parsing LEF58_CORNERSPACING" <<endl;
         getLef58CornerSpacing(data, tmpLayer, layer->propValue(i));
        }
        if (!strcmp(layer->propName(i), "LEF58_SPACING") && layer->propIsString(i)) {
          //cout <<"name:     " <<layer->propName(i) <<endl;
          //cout <<"value:    " <<layer->propValue(i) <<endl;
          getLef58Spacing(data, tmpLayer, layer->propValue(i));
        } else if (!strcmp(layer->propName(i), "LEF57_SPACING") && layer->propIsString(i)) {
          getLef58Spacing(data, tmpLayer, layer->propValue(i));
        } else if (!strcmp(layer->propName(i), "LEF58_SPACINGTABLE") && layer->propIsString(i)) {
          //cout <<"name:     " <<layer->propName(i) <<endl;
          //cout <<"value:    " <<layer->propValue(i) <<endl;
          getLef58SpacingTable(data, tmpLayer, layer->propValue(i));
        } else if (!strcmp(layer->propName(i), "LEF58_RIGHTWAYONGRIDONLY") && layer->propIsString(i)) {
          getLef58RightWayOnGridOnly(data, tmpLayer, layer->propValue(i));
        } else if (!strcmp(layer->propName(i), "LEF58_RECTONLY") && layer->propIsString(i)) {
          getLef58RectOnly(data, tmpLayer, layer->propValue(i));
        } else if (!strcmp(layer->propName(i), "LEF58_MINSTEP") && layer->propIsString(i)) {
          // cout <<"name:     " <<layer->propName(i) <<endl;
          // cout <<"value:    " <<layer->propValue(i) <<endl;
          getLef58MinStep(data, tmpLayer, layer->propValue(i));
        } else {
          //cout <<"  name:     " <<layer->propName(i) <<endl;
        }
      }
    }

    // read minArea rule
    if (layer->hasArea()) {
      frCoord minArea = frCoord(round(layer->area() * ((io::Parser*)data)->tech->getDBUPerUU() * ((io::Parser*)data)->tech->getDBUPerUU()));
      unique_ptr<frConstraint> uCon = make_unique<frAreaConstraint>(minArea);
      auto rptr = static_cast<frAreaConstraint*>(uCon.get());
      ((io::Parser*)data)->tech->addUConstraint(uCon);
      //std::cout << "Add minArea constraint to " << tmpLayer->getName() << "\n";
      tmpLayer->setAreaConstraint(rptr);
    }

    if (layer->hasMinstep()) {
      if (layer->numMinstep() > 1) {
        std::cout << "ERROR: only one minStep rule should be defined for a given layer. Only the last one is checked\n";
      }
      for (int i = 0; i < layer->numMinstep(); ++i) {
        unique_ptr<frConstraint> uCon = make_unique<frMinStepConstraint>();
        auto rptr = static_cast<frMinStepConstraint*>(uCon.get());
        if (layer->hasMinstepType(i)) {
          if (strcmp(layer->minstepType(i), "INSIDECORNER") == 0) {
            rptr->setInsideCorner(true);
            rptr->setOutsideCorner(false);
            rptr->setStep(false);
            rptr->setMinstepType(frMinstepTypeEnum::INSIDECORNER);
          } else if (strcmp(layer->minstepType(i), "OUTSIDECORNER") == 0) {
            rptr->setInsideCorner(false);
            rptr->setOutsideCorner(true);
            rptr->setStep(false);
            rptr->setMinstepType(frMinstepTypeEnum::OUTSIDECORNER);
          } else if (strcmp(layer->minstepType(i), "STEP") == 0) {
            rptr->setInsideCorner(false);
            rptr->setOutsideCorner(false);
            rptr->setStep(true);
            rptr->setMinstepType(frMinstepTypeEnum::STEP);
          }
        } else {
           rptr->setMinstepType(frMinstepTypeEnum::OUTSIDECORNER);
        }
        if (layer->hasMinstepLengthsum(i)) {
          rptr->setMaxLength(frCoord(layer->minstepLengthsum(i) * ((io::Parser*)data)->tech->getDBUPerUU()));
        }
        if (layer->hasMinstepMaxedges(i)) {
          rptr->setMaxEdges(layer->minstepMaxedges(i));
          rptr->setInsideCorner(true);
          rptr->setOutsideCorner(true);
          rptr->setStep(true);
          rptr->setMinstepType(frMinstepTypeEnum::UNKNOWN);
        }
        rptr->setMinStepLength(layer->minstep(i) * ((io::Parser*)data)->tech->getDBUPerUU());
        ((io::Parser*)data)->tech->addUConstraint(uCon);
        //std::cout << "Add minStep constraint to " << tmpLayer->getName() << "\n";
        tmpLayer->setMinStepConstraint(rptr);
      }
    }

    // read minHole rule
    for (int i = 0; i < layer->numMinenclosedarea(); ++i) {
      frCoord minEnclosedArea = frCoord(round(layer->minenclosedarea(i) * ((io::Parser*)data)->tech->getDBUPerUU() * ((io::Parser*)data)->tech->getDBUPerUU()));
      frCoord minEnclosedWidth = -1;
      if (layer->hasMinenclosedareaWidth(i)) {
        minEnclosedWidth = frCoord(round(layer->minenclosedareaWidth(i) * ((io::Parser*)data)->tech->getDBUPerUU()));
        cout << "Warning: minEnclosedArea constraint with width is not supported, skipped\n";
        continue;
      }
      auto minEnclosedAreaConstraint = make_unique<frMinEnclosedAreaConstraint>(minEnclosedArea);
      if (minEnclosedWidth != -1) {
        minEnclosedAreaConstraint->setWidth(minEnclosedWidth);
      }
      tmpLayer->addMinEnclosedAreaConstraint(minEnclosedAreaConstraint.get());
      unique_ptr<frConstraint> minEnclosedAreaTempPtr = std::move(minEnclosedAreaConstraint);
      ((io::Parser*)data)->tech->addUConstraint(minEnclosedAreaTempPtr);
    }

    // read spacing rule
    for (int i = 0; i < layer->numSpacing(); ++i) {
      //std::shared_ptr<frSpacingConstraint> minSpacingCosntraint;
      frCoord minSpacing = frCoord(round(layer->spacing(i) * ((io::Parser*)data)->tech->getDBUPerUU()));
      // minSpacingCosntraint = make_shared<frMinSpacingConstraint>(minSpacing);
      if (layer->hasSpacingRange(i)) {
        cout <<" WARNING: hasSpacing Range unsupported" <<endl;
      } else if (layer->hasSpacingLengthThreshold(i)) {
        cout <<" WARNING: hasSpacingLengthThreshold unsupported" <<endl;
      } else if (layer->hasSpacingEndOfLine(i)) {
        // new
        unique_ptr<frConstraint> uCon = make_unique<frSpacingEndOfLineConstraint>();
        auto rptr = static_cast<frSpacingEndOfLineConstraint*>(uCon.get());
        if (enableOutput) {
          cout <<"  SPACING " <<layer->spacing(i) <<" ENDOFLINE " <<layer->spacingEolWidth(i)
               <<" WITHIN " <<layer->spacingEolWithin(i);
        }
        frCoord eolWidth = frCoord(round(layer->spacingEolWidth(i) * ((io::Parser*)data)->tech->getDBUPerUU()));
        frCoord eolWithin = frCoord(round(layer->spacingEolWithin(i) * ((io::Parser*)data)->tech->getDBUPerUU()));
        rptr->setMinSpacing(minSpacing);
        rptr->setEolWidth(eolWidth);
        rptr->setEolWithin(eolWithin);
        if (layer->hasSpacingParellelEdge(i)) {
          if (enableOutput) {
            cout <<" PARALLELEDGE " <<layer->spacingParSpace(i) <<" WITHIN " <<layer->spacingParWithin(i);
            if (layer->hasSpacingTwoEdges(i)) {
              cout <<" TWOEDGES";
            }
          }
          frCoord parSpace = frCoord(round(layer->spacingParSpace(i) * ((io::Parser*)data)->tech->getDBUPerUU()));
          frCoord parWithin = frCoord(round(layer->spacingParWithin(i) * ((io::Parser*)data)->tech->getDBUPerUU()));
          rptr->setParSpace(parSpace);
          rptr->setParWithin(parWithin);
          rptr->setTwoEdges(layer->hasSpacingTwoEdges(i));
        }
        if (enableOutput) {
          cout <<" ;" <<endl;
        }
        ((io::Parser*)data)->tech->addUConstraint(uCon);
        tmpLayer->addEolSpacing(rptr);

        // double check
        //if (enableDoubleCheck) {
        //  cout <<"@ SPACING " <<minSpacing <<" ENDOFLINE " <<eolWidth <<" WITHIN " <<eolWithin;
        //  if (rptr->hasParallelEdge()) {
        //    cout <<" PARALLELEDGE " <<rptr->getParSpace();
        //    cout <<" WITHIN " <<rptr->getParSpace();
        //    if (rptr->hasTwoEdges()) {
        //      cout <<" TWOEDGES";
        //    }
        //  }
        //  cout <<" ;" <<endl;
        //  cout <<"eol size = " <<tmpLayer->getEolSpacing().size() <<endl;
        //}
      } else if (layer->hasSpacingSamenet(i)) {
        bool pgOnly = layer->hasSpacingSamenetPGonly(i);
        if (enableOutput) {
          cout <<"  SPACING " <<layer->spacing(i) <<" SAMENET ";
          if (pgOnly) {
            cout <<"PGONLY ";
          }
          cout <<endl;
        }
        unique_ptr<frConstraint> uCon = make_unique<frSpacingSamenetConstraint>(minSpacing, pgOnly);
        auto rptr = uCon.get();
        ((io::Parser*)data)->tech->addUConstraint(uCon);
        if (tmpLayer->hasSpacingSamenet()) {
          cout <<"Warning: new SPACING SAMENET overrides old SPACING SAMENET rule" <<endl;
        }
        tmpLayer->setSpacingSamenet(static_cast<frSpacingSamenetConstraint*>(rptr));
      } else if (layer->hasSpacingNotchLength(i)) {
        cout <<" WARNING: hasSpacingNotchLength unsupported" <<endl;
      } else if (layer->hasSpacingEndOfNotchWidth(i)) {
        cout <<" WARNING: hasSpacingEndOfNotchWidth unsupported" <<endl;
      } else { // min spacing
        // old
        if (enableOutput) {
          cout <<"  SPACING " <<layer->spacing(i) <<" ;" <<endl;
        }
        //auto spacingConstraint = make_shared<frSpacingConstraint>(minSpacing);
        //((io::Parser*)data)->tech->addConstraint(spacingConstraint);
        //tmpLayer->addConstraint(spacingConstraint);
        // new
        //unique_ptr<frConstraint> uCon = make_unique<frSpacingConstraint>(minSpacing);
        //auto rptr = uCon.get();

        frCollection<frCoord> rowVals(1, 0), colVals(1, 0);
        frCollection<frCollection<frCoord> > tblVals(1, {minSpacing});
        frString rowName("WIDTH"), colName("PARALLELRUNLENGTH");
        unique_ptr<frConstraint> uCon = make_unique<frSpacingTablePrlConstraint>(fr2DLookupTbl(rowName, rowVals, colName, colVals, tblVals));
        auto rptr = static_cast<frSpacingTablePrlConstraint*>(uCon.get());
        ((io::Parser*)data)->tech->addUConstraint(uCon);
        if (tmpLayer->getMinSpacing()) {
          cout <<"Warning: new SPACING overrides old SPACING rule" <<endl;
        }
        tmpLayer->setMinSpacing(rptr);
      }
    }

    // read spacingTable
    for (int i = 0; i < layer->numSpacingTable(); ++i) {
      // old
      std::shared_ptr<frSpacingTableConstraint> spacingTableConstraint;
      auto spTable = layer->spacingTable(i);
      if (spTable->isInfluence()) {
        cout <<" WARNING: SPACINGTABLE INFLUENCE unsupported" <<endl;
      } else if (spTable->isParallel()) {
        // old
        shared_ptr<fr2DLookupTbl<frCoord, frCoord, frCoord> > prlTbl;
        auto parallel = spTable->parallel();
        frCollection<frCoord> rowVals, colVals;
        frCollection<frCollection<frCoord> > tblVals;
        frCollection<frCoord> tblRowVals;
        frString rowName("WIDTH"), colName("PARALLELRUNLENGTH");
        if (enableOutput) {
          cout <<"  SPACINGTABLE" <<endl;
          cout <<"  PARALLELRUNLENGTH";
        }
        for (int j = 0; j < parallel->numLength(); ++j) {
          frCoord prl = frCoord(round(parallel->length(j) * ((io::Parser*)data)->tech->getDBUPerUU()));
          if (enableOutput) {
            cout <<" " <<prl * 1.0 / ((io::Parser*)data)->tech->getDBUPerUU();
          }
          colVals.push_back(prl);
        }
        for (int j = 0; j < parallel->numWidth(); ++j) {
          frCoord width = frCoord(round(parallel->width(j) * ((io::Parser*)data)->tech->getDBUPerUU()));
          rowVals.push_back(width);
          if (enableOutput) {
            cout <<endl <<"  WIDTH " <<width * 1.0 / ((io::Parser*)data)->tech->getDBUPerUU();
          }
          tblRowVals.clear();
          for (int k = 0; k < parallel->numLength(); ++k) {
            //frCoord prl = frCoord(round(parallel->length(k) * ((io::Parser*)data)->tech->getDBUPerUU()));
            frCoord spacing = frCoord(round(parallel->widthSpacing(j, k) * ((io::Parser*)data)->tech->getDBUPerUU()));
            tblRowVals.push_back(spacing);
            if (enableOutput) {
              cout <<" " <<spacing * 1.0 / ((io::Parser*)data)->tech->getDBUPerUU();
            }
          }
          tblVals.push_back(tblRowVals);
        }
        if (enableOutput) {
          cout <<" ;" <<endl;
        }
        // old
        prlTbl = make_shared<fr2DLookupTbl<frCoord, frCoord, frCoord> >(rowName, rowVals, colName, colVals, tblVals);
        spacingTableConstraint = make_shared<frSpacingTableConstraint>(prlTbl);
        ((io::Parser*)data)->tech->addConstraint(spacingTableConstraint);
        tmpLayer->addConstraint(spacingTableConstraint);
        //if (tmpLayer->getLayerNum() == 2) {
        //  prlTbl->printTbl();
        //  cout <<"should crash here" <<flush <<prlTbl->find(140, 160) <<flush <<endl;
        //  exit(0);
        //}

        // new
        unique_ptr<frConstraint> uCon = make_unique<frSpacingTablePrlConstraint>(fr2DLookupTbl(rowName, rowVals, colName, colVals, tblVals));
        auto rptr = static_cast<frSpacingTablePrlConstraint*>(uCon.get());
        //cout <<"@test " <<rptr->find(0.47*2000, 0.47*2000) / 2000.0 <<endl;
        //cout <<"@test " <<rptr->find(0.47*2000, 0.48*2000) / 2000.0 <<endl;
        //cout <<"@test " <<rptr->find(0.46*2000, 0.48*2000) / 2000.0 <<endl;
        //cout <<"@test " <<rptr->find(0.47*2000, 0.46*2000) / 2000.0 <<endl;
        ((io::Parser*)data)->tech->addUConstraint(uCon);
        if (tmpLayer->getMinSpacing()) {
          cout <<"Warning: new SPACINGTABLE PARALLELRUNLENGTH overrides old SPACING rule" <<endl;
        }
        tmpLayer->setMinSpacing(rptr);
      } else { // two width spacing rule
        auto tw = spTable->twoWidths();
        //bool hasPrl = false;
        frCoord defaultPrl = -abs(frCoord(round(tw->widthSpacing(0,0) * ((io::Parser*)data)->tech->getDBUPerUU())));
        //cout <<"default prl: " <<defaultPrl <<endl;
        frCollection<frSpacingTableTwRowType> rowVals, colVals;
        frCollection<frCollection<frCoord> > tblVals;
        frCollection<frCoord> tblRowVals;
        frString rowName("WIDTH1PRL"), colName("WIDTH2PRL");
        if (enableOutput) {
          cout <<"  SPACINGTABLE TWOWIDTHS";
        }
        for (int j = 0; j < tw->numWidth(); ++j) {
          frCoord width = frCoord(round(tw->width(j) * ((io::Parser*)data)->tech->getDBUPerUU()));
          frCoord prl   = defaultPrl;
          if (enableOutput) {
            cout <<endl <<"    WIDTH " <<tw->width(j);
          }
          if (tw->hasWidthPRL(j)) {
            if (enableOutput) {
              cout <<" PRL " <<tw->widthPRL(j);
            }
            prl = frCoord(round(tw->widthPRL(j) * ((io::Parser*)data)->tech->getDBUPerUU()));
            defaultPrl = prl;
            //hasPrl = true;
          } else {
            //if (!hasPrl) {
            //  defaultPrl = -abs(frCoord(round(tw->widthSpacing(j,0) * ((io::Parser*)data)->tech->getDBUPerUU())));
            //  prl = defaultPrl;
            //}
          }
          colVals.push_back(frSpacingTableTwRowType(width, prl));
          rowVals.push_back(frSpacingTableTwRowType(width, prl));
          tblRowVals.clear();
          for (int k = 0; k < tw->numWidthSpacing(j); k++) {
            if (enableOutput) {
              cout <<" " <<tw->widthSpacing(j, k);
            }
            frCoord spacing = frCoord(round(tw->widthSpacing(j, k) * ((io::Parser*)data)->tech->getDBUPerUU()));
            tblRowVals.push_back(spacing);
          }
          tblVals.push_back(tblRowVals);
        }
        if (enableOutput) {
          cout <<" ;" <<endl;
        }
        unique_ptr<frConstraint> uCon = make_unique<frSpacingTableTwConstraint>(fr2DLookupTbl(rowName, rowVals, colName, colVals, tblVals));
        auto rptr = static_cast<frSpacingTableTwConstraint*>(uCon.get());
        //cout <<"@test " <<rptr->find(0.156*2000, 0.072*2000, 0.000*2000) / 2000.0 <<endl;
        //cout <<"@test " <<rptr->find(0.156*2000, 0.156*2000, 0.000*2000) / 2000.0 <<endl;
        //cout <<"@test " <<rptr->find(0.209*2000, 0.072*2000, 0.300*2000) / 2000.0 <<endl;
        //cout <<"@test " <<rptr->find(0.209*2000, 0.156*2000, 0.300*2000) / 2000.0 <<endl;
        //cout <<"@test " <<rptr->find(0.000*2000, 0.000*2000, -0.001*2000) / 2000.0 <<endl;
        //cout <<"@test " <<rptr->find(0.000*2000, 0.000*2000, 0.000*2000) / 2000.0 <<endl;
        //cout <<"@test " <<rptr->find(0.000*2000, 0.000*2000, 0.300*2000) / 2000.0 <<endl;
        ((io::Parser*)data)->tech->addUConstraint(uCon);
        if (tmpLayer->getMinSpacing()) {
          cout <<"Warning: new SPACINGTABLE TWOWIDTHS overrides old SPACING rule" <<endl;
        }
        tmpLayer->setMinSpacing(rptr);
        //vector<int> tttttest = {0,1,2,3,4,5,6,7};
        //auto it1 = upper_bound(tttttest.begin(), tttttest.end(), -1);
        //--it1;
        //auto it2 = upper_bound(tttttest.begin(), tttttest.end(), 3);
        //--it2;
        //cout <<"dist1: " <<distance(tttttest.begin(), it1) <<endl;
        //cout <<"dist2: " <<distance(tttttest.begin(), it2) <<endl;

      }
    }

    for (int i = 0; i < layer->numMinimumcut(); i++) {
      double dbu = ((io::Parser*)data)->tech->getDBUPerUU();
      unique_ptr<frConstraint> uCon = make_unique<frMinimumcutConstraint>();
      auto rptr = static_cast<frMinimumcutConstraint*>(uCon.get());

      //if (enableOutput) {
      //  cout <<"  MINIMUMCUT " <<layer->minimumcut(i) <<" WIDTH " <<layer->minimumcutWidth(i);
      //}
      rptr->setNumCuts(layer->minimumcut(i));
      rptr->setWidth(frCoord(round(layer->minimumcutWidth(i) * dbu)));

      if (layer->hasMinimumcutWithin(i)) {
        //if (enableOutput) {
        //  cout <<" WITHIN " <<layer->minimumcutWithin(i);
        //}
        rptr->setWithin(frCoord(round(layer->minimumcutWithin(i) * dbu)));
      }

      if (layer->hasMinimumcutConnection(i)) {
        //if (enableOutput) {
        //  cout <<" " <<layer->minimumcutConnection(i);
        //}
        if (strcmp(layer->minimumcutConnection(i), "FROMABOVE") == 0) {
          rptr->setConnection(frMinimumcutConnectionEnum::FROMABOVE);
        } else if (strcmp(layer->minimumcutConnection(i), "FROMBELOW") == 0) {
          rptr->setConnection(frMinimumcutConnectionEnum::FROMBELOW);
        } else {
          cout <<"Error: layer minimumcut unsupporterd connection type" <<endl;
          exit(1);
        }
      }

      // hasMinimumcutNumCuts actually outputs whether there is [LENGTH length WITHIN distance]
      if (layer->hasMinimumcutNumCuts(i)) {
        //if (enableOutput) {
        //  cout <<" LENGTH " <<layer->minimumcutLength(i) <<" WITHIN " <<layer->minimumcutDistance(i);
        //}
        rptr->setLength(frCoord(round(layer->minimumcutLength(i) * dbu)), frCoord(round(layer->minimumcutDistance(i) * dbu)));
      }

      ((io::Parser*)data)->tech->addUConstraint(uCon);
      tmpLayer->addMinimumcutConstraint(rptr);
      //if (enableOutput) {
      //  cout <<" ;" <<endl;
      //}
      if (enableOutput) {
        cout <<"  MINIMUMCUT " <<rptr->getNumCuts() <<" WIDTH " <<rptr->getWidth() / dbu;
        if (rptr->hasWithin()) {
          cout <<" WITHIN " <<rptr->getCutDistance() / dbu;
        }
        if (rptr->hasConnection()) {
          switch(rptr->getConnection()) {
            case frMinimumcutConnectionEnum::FROMABOVE:
              cout <<" FROMABOVE";
              break;
            case frMinimumcutConnectionEnum::FROMBELOW:
              cout <<" FROMBELOW";
              break;
            default:
              cout <<" UNKNOWN";
          }
        }
        if (rptr->hasLength()) {
          cout <<" LENGTH " <<rptr->getLength() / dbu <<" WITHIN " <<rptr->getDistance() / dbu;
        }
        cout <<" ;" <<endl;
      }
    }
  // } else if (strcmp(layer->type(), "CUT") == 0 && ((io::Parser*)data)->readLayerCnt > 0) {
  } else if (strcmp(layer->type(), "CUT") == 0) {
    // add default masterslice layer if LEF does not have one
    if (((io::Parser*)data)->readLayerCnt == 0) {
      unique_ptr<frLayer> uMSLayer = make_unique<frLayer>();
      auto tmpMSLayer = uMSLayer.get();
      tmpMSLayer->setLayerNum(((io::Parser*)data)->readLayerCnt++);
      tmpMSLayer->setName(masterSliceLayerName);
      ((io::Parser*)data)->tech->addLayer(uMSLayer);
      tmpMSLayer->setType(frLayerTypeEnum::MASTERSLICE);
      if (enableOutput) {
        cout <<"\n";
        cout <<"LAYER     " <<tmpMSLayer->getName() <<endl;
        cout <<"  TYPE      " <<"MASTERSLICE" <<endl;
        cout <<"  layerNum  " <<tmpMSLayer->getLayerNum() <<endl;
      }
    }
    if (enableOutput) {
      cout <<"\n";
      cout <<"LAYER "       <<layer->name() <<endl;
      cout <<"  TYPE      " <<layer->type() <<endl;
      cout <<"  layerNum  " <<((io::Parser*)data)->readLayerCnt <<endl;
    }
    tmpLayer->setLayerNum(((io::Parser*)data)->readLayerCnt++);
    tmpLayer->setName(layer->name());
    tmpLayer->setType(frLayerTypeEnum::CUT);
    ((io::Parser*)data)->tech->addLayer(uLayer);
    //tmpLayer.idx        = ((FlexRoute*)data)->readLayerCnt;
    //tmpLayer.layerName  = layer->name();
    //tmpLayer.type       = layer->type();
    //if (layer->numSpacing() > 1) {
    //  cout << "NumSpacing = " << layer->numSpacing() << endl;
    //  tmpLayer.minSpacing = 0;
    //  // cout <<"Unsupported CUT spacing!!!" <<endl;
    //  // exit(2);
    //}
    //// TODO: need to handle multiple spacing rules
    //for (int i = 0; i < layer->numSpacing(); ++i) {
    //  if (layer->hasSpacingAdjacent(i)) {
    //    cout <<"  SPACING " <<layer->spacing(i) <<" ADJACENTCUTS " <<layer->spacingAdjacentCuts(i)
    //         <<" WITHIN " <<layer->spacingAdjacentWithin(i) <<endl;
    //  } else {
    //    tmpLayer.minSpacing = max(tmpLayer.minSpacing, loc_t(round(layer->spacing(i)* ((FlexRoute*)data)->units)));
    //    cout <<"  SPACING " <<layer->spacing(i) <<endl;
    //  }
    //}
    //((FlexRoute*)data)->layers.push_back(tmpLayer);
    //
    //((FlexRoute*)data)->layer2Idx[tmpLayer.layerName] = tmpLayer.idx;
    //
    //++(((FlexRoute*)data)->readLayerCnt);

    auto shortConstraint = make_shared<frShortConstraint>();
    // std::cout << "add shortConstraint to layer " <<tmpLayer->getName() << "\n";
    ((io::Parser*)data)->tech->addConstraint(shortConstraint);
    tmpLayer->addConstraint(shortConstraint);
    tmpLayer->setShortConstraint(shortConstraint.get());

    // read spacing constraint
    for (int i = 0; i < layer->numSpacing(); ++i) {
      std::shared_ptr<frCutSpacingConstraint> cutSpacingConstraint;
      frCoord cutArea = frCoord(round(layer->spacingArea(i) * ((io::Parser*)data)->tech->getDBUPerUU()));
      frCoord cutSpacing = frCoord(round(layer->spacing(i) * ((io::Parser*)data)->tech->getDBUPerUU()));
      bool centerToCenter = layer->hasSpacingCenterToCenter(i);
      bool sameNet = layer->hasSpacingSamenet(i);
      bool stack = layer->hasSpacingLayerStack(i);
      bool exceptSamePGNet = layer->hasSpacingSamenetPGonly(i);
      bool parallelOverlap = layer->hasSpacingParallelOverlap(i);
      frString secondLayerName = layer->hasSpacingName(i) ? string(layer->spacingName(i)) : string("");
      int adjacentCuts = layer->spacingAdjacentCuts(i);
      frCoord cutWithin = frCoord(round(layer->spacingAdjacentWithin(i) * ((io::Parser*)data)->tech->getDBUPerUU()));

      // std::cout << cutSpacing << " " << centerToCenter << " " << sameNet << " " << stack << " " << exceptSamePGNet
      //           << " " << parallelOverlap << " " << secondLayerName << " " << adjacentCuts << " " << cutWithin << "\n";

      // std::cout << "raw cutArea = " << layer->spacingArea(i) << "\n";
      // std::cout << "cutArea = " << cutArea << "\n";
      // initialize for invalid variables
      cutArea = (cutArea == 0) ? -1 : cutArea;
      cutWithin = (cutWithin == 0) ? -1 : cutWithin;
      adjacentCuts = (adjacentCuts == 0) ? -1 : adjacentCuts;
      // std::cout << "cutArea = " << cutArea << "\n";

      if (cutWithin != -1 && cutWithin < cutSpacing) {
        cout << "Warning: cutWithin is smaller than cutSpacing for ADJACENTCUTS on layer " << layer->name()
             << ", please check your rule definition\n";
      }

      // if (layer->hasSpacingAdjacent(i)) {

      // } else {

      // }

      cutSpacingConstraint = make_shared<frCutSpacingConstraint>(cutSpacing,
                                                              centerToCenter,
                                                              sameNet,
                                                              secondLayerName,
                                                              stack,
                                                              adjacentCuts,
                                                              cutWithin,
                                                              exceptSamePGNet,
                                                              parallelOverlap,
                                                              cutArea);

      ((io::Parser*)data)->tech->addConstraint(cutSpacingConstraint);
      tmpLayer->addConstraint(cutSpacingConstraint);
      tmpLayer->addCutSpacingConstraint(cutSpacingConstraint.get());

    }

    // lef58
    //cout <<"number of props " <<layer->numProps() <<endl;
    for (int i = 0; i < layer->numProps(); i++) {
      if (string(layer->propName(i)) == string("LEF58_ENCLOSUREEDGE") ||
          string(layer->propName(i)) == string("LEF58_ENCLOSURE") ||
          string(layer->propName(i)) == string("LEF58_ENCLOSURETABLE")
         ) {
        ;
      } else {
        //cout <<"name:     " <<layer->propName(i) <<endl;
        //cout <<"value:    " <<layer->propValue(i) <<endl;
        //cout <<"number:   " <<layer->propNumber(i) <<endl;
        //cout <<"type:     " <<layer->propType(i) <<endl;
        //cout <<"isNumber: " <<layer->propIsNumber(i) <<endl;
        //cout <<"isString: " <<layer->propIsString(i) <<endl;
        // if (!strcmp(layer->propName(i), "LEF58_CORNERSPACING") && layer->propIsString(i)) {
        //   //cout <<"name:     " <<layer->propName(i) <<endl;
        //   //cout <<"value:    " <<layer->propValue(i) <<endl;
        //   getLef58CornerSpacing(data, layer->propValue(i));
        // }
        if (!strcmp(layer->propName(i), "LEF58_CUTCLASS") && layer->propIsString(i)) {
          // cout <<"name:     " <<layer->propName(i) <<endl;
          // cout <<"value:    " <<layer->propValue(i) <<endl;
          getLef58CutClass(data, tmpLayer, layer->propValue(i));
          // cout << "@@@" << tmpLayer->getName() << "\n";
          // tmpLayer->printCutClasses();
        } else if (!strcmp(layer->propName(i), "LEF58_SPACING") && layer->propIsString(i)) {
          //cout <<"name:     " <<layer->propName(i) <<endl;
          //cout <<"value:    " <<layer->propValue(i) <<endl;
          getLef58CutSpacing(data, tmpLayer, layer->propValue(i));
        } else if (!strcmp(layer->propName(i), "LEF58_SPACINGTABLE") && layer->propIsString(i)) {
          //cout <<"name:     " <<layer->propName(i) <<endl;
          //cout <<"value:    " <<layer->propValue(i) <<endl;
          getLef58CutSpacingTable(data, tmpLayer, layer->propValue(i));
        } else {
          cout <<" Unsupported property name:     " <<layer->propName(i) <<endl;
        }
      }
    }
  } else if (strcmp(layer->type(), "MASTERSLICE") == 0) {
    bool hasWell = false;
    for (int i = 0; i < layer->numProps(); i++) {
      if (string(layer->propName(i)) == string("LEF58_TYPE")) {
        if (layer->propValue(i) == string("TYPE PWELL") ||
            layer->propValue(i) == string("TYPE NWELL")) {
          hasWell = true;
        }
      }
    }
    if (!hasWell) {
      masterSliceLayerName = string(layer->name());
    }
  } else {
    ;
  }

  return 0;
}
