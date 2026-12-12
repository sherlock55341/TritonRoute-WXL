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

int io::Parser::getDefBlockages(defrCallbackType_e type, defiBlockage* blockage, defiUserData data) {
  // bool enableOutput = true;
  bool enableOutput = false;
  if ((type != defrBlockageCbkType)) {
    cout << "Type is not defrBlockageCbkType!" << endl;
    exit(1);
  }

  frLayerNum layerNum = -1;
  string layerName;
  // blockage
  auto blkIn = make_unique<frBlockage>();
  blkIn->setId(((io::Parser*)data)->numBlockages);
  ((io::Parser*)data)->numBlockages++;
  // pin
  auto pinIn = make_unique<frPin>();
  pinIn->setId(0);

  if (blockage->hasLayer()) {
    layerName = blockage->layerName();
    if (((io::Parser*)data)->tech->name2layer.find(layerName) != ((io::Parser*)data)->tech->name2layer.end()) {
      layerNum = ((io::Parser*)data)->tech->name2layer[layerName]->getLayerNum();
    } else {
        cout << "Warning: DEF OBS on layer " << layerName <<" is skipped..." << endl;
      // }
      layerNum = -1;
      return 0;
    }
    if (blockage->hasComponent()) {
      cout << "Unsupported syntax in DEF BLOCKAGE, skipped...\n";
      return 0;
    }
    if (blockage->hasSlots()) {
      cout << "Unsupported syntax in DEF BLOCKAGE, skipped...\n";
      return 0;
    }
    if (blockage->hasFills()) {
      cout << "Unsupported syntax in DEF BLOCKAGE, skipped...\n";
      return 0;
    }
    if (blockage->hasPushdown()) {
      cout << "Unsupported syntax in DEF BLOCKAGE, skipped...\n";
      return 0;
    }
    if (blockage->hasExceptpgnet()) {
      cout << "Unsupported syntax in DEF BLOCKAGE, skipped...\n";
      return 0;
    }
    if (blockage->hasMask()) {
      cout << "Unsupported syntax in DEF BLOCKAGE, skipped...\n";
      return 0;
    }
    if (blockage->hasSpacing()) {
      cout << "Unsupported syntax in DEF BLOCKAGE, skipped...\n";
      return 0;
    }
    if (blockage->hasDesignRuleWidth()) {
      cout << "Unsupported syntax in DEF BLOCKAGE, skipped...\n";
      return 0;
    }
  } else if (blockage->hasPlacement()) {
    cout << "Warning: DEF placement OBS is skipped..." << endl;
    return 0;
  }

  for (int i = 0; i < blockage->numRectangles(); i++) {
    // DEF is already DBU
    frCoord xl = blockage->xl(i);
    frCoord yl = blockage->yl(i);
    frCoord xh = blockage->xh(i);
    frCoord yh = blockage->yh(i);
    // pinFig
    unique_ptr<frRect> pinFig = make_unique<frRect>();
    pinFig->setBBox(frBox(xl, yl, xh, yh));
    pinFig->addToPin(pinIn.get());
    pinFig->setLayerNum(layerNum);
    // pinFig completed
    unique_ptr<frPinFig> uptr(std::move(pinFig));
    pinIn->addPinFig(uptr);
    Rectangle pinFigRect(xl, yl, xh, yh);
    // std::cout << "(" << xl << ", " << yl << ") -- (" << xh << ", " << yh << ")\n";
    pinIn->addLayerShape(layerNum, pinFigRect);
    // pin completed
    if (enableOutput) {
      cout <<"      RECT " <<blockage->xl(i) <<" " <<blockage->yl(i) <<" " <<blockage->xh(i) <<" " <<blockage->yh(i) <<" ;" <<endl;
    }
  }

  for (int i = 0; i < blockage->numPolygons(); i++) {
    cout << "Unsupported syntax in DEF BLOCKAGE, skipped...\n";
    continue;
  }

  blkIn->setPin(pinIn);
  ((io::Parser*)data)->tmpBlock->addBlockage(blkIn);

  return 0;

}

int io::Parser::getDefVias(defrCallbackType_e type, defiVia* via, defiUserData data) {
  auto& parser = *static_cast<io::Parser*>(data);
  //bool enableOutput = true;
  bool enableOutput = false;
  if ((type != defrViaCbkType)) {
    cout <<"Type is not defrViaCbkType!" <<endl;
    exit(1);
  }

  if (enableOutput) {
    cout <<"- " <<via->name() <<endl;
    //cout <<"  numLayers = " <<via->numLayers() <<endl;
  }
  // viaRule defined via
  if (via->hasViaRule()) {
    char* viaRuleName;
    char* botLayer;
    char* cutLayer;
    char* topLayer;
    int xSize, ySize, xCutSpacing, yCutSpacing, xBotEnc, yBotEnc, xTopEnc, yTopEnc;
    via->viaRule(&viaRuleName, &xSize, &ySize, &botLayer, &cutLayer, &topLayer,
                 &xCutSpacing, &yCutSpacing, &xBotEnc, &yBotEnc, &xTopEnc, &yTopEnc);
    int xOffset = 0;
    int yOffset = 0;
    if (via->hasOrigin()) {
      via->origin(&xOffset, &yOffset);
    }
    int xBotOffset = 0;
    int yBotOffset = 0;
    int xTopOffset = 0;
    int yTopOffset = 0;
    if (via->hasOffset()) {
      via->offset(&xBotOffset, &yBotOffset, &xTopOffset, &yTopOffset);
    }
    int numCutRows = 1;
    int numCutCols = 1;
    if (via->hasRowCol()) {
      via->rowCol(&numCutRows, &numCutCols);
    }
    if (enableOutput) {
      cout <<" + VIARULE "    <<viaRuleName <<endl;
      //cout <<" + CUTSIZE " <<xSize * 1.0 / parser.tmpBlock->getDBUPerUU() <<" "
      //                     <<ySize * 1.0 / parser.tmpBlock->getDBUPerUU() <<endl;
      cout <<" + CUTSIZE "    <<xSize       <<" " <<ySize       <<endl;
      cout <<" + LAYERS "     <<botLayer    <<" " <<cutLayer    <<" "   <<topLayer <<endl;
      cout <<" + CUTSPACING " <<xCutSpacing <<" " <<yCutSpacing <<endl;
      cout <<" + ENCLOSURE "  <<xBotEnc     <<" " <<yBotEnc     <<" "
                              <<xTopEnc     <<" " <<yTopEnc     <<endl;
      if (via->hasRowCol()) {
        cout <<" + ROWCOL " <<numCutRows <<" " <<numCutCols <<endl;
      }
      if (via->hasOrigin()) {
        cout <<" + ORIGIN " <<xOffset <<" " <<yOffset <<endl;
      }
      if (via->hasOffset()) {
        cout <<" + OFFSET " <<xBotOffset <<" " <<yBotOffset <<" " <<xTopOffset <<" " <<yTopOffset <<endl;
      }
      cout <<" ;" <<endl;

    }

    // create cut figs
    frLayerNum cutLayerNum = 0;
    if (parser.tech->name2layer.find(cutLayer) == parser.tech->name2layer.end()) {
      cout <<"Error: cannot find cut layer" <<endl;
      exit(1);
    } else {
      cutLayerNum = parser.tech->name2layer.find(cutLayer)->second->getLayerNum();
    }
    frLayerNum botLayerNum = 0;
    if (parser.tech->name2layer.find(botLayer) == parser.tech->name2layer.end()) {
      cout <<"Error: cannot find bot layer" <<endl;
      exit(1);
    } else {
      botLayerNum = parser.tech->name2layer.find(botLayer)->second->getLayerNum();
    }
    // create cut figs
    frLayerNum topLayerNum = 0;
    if (parser.tech->name2layer.find(topLayer) == parser.tech->name2layer.end()) {
      cout <<"Error: cannot find top layer" <<endl;
      exit(1);
    } else {
      topLayerNum = parser.tech->name2layer.find(topLayer)->second->getLayerNum();
    }

    frCoord currX = 0;
    frCoord currY = 0;
    vector<unique_ptr<frShape> > cutFigs;
    for (int i = 0; i < numCutRows; i++) {
      currX = 0;
      for (int j = 0; j < numCutCols; j++) {
        auto rect = make_unique<frRect>();
        frBox tmpBox(currX, currY, currX + xSize, currY + ySize);
        rect->setBBox(tmpBox);
        rect->setLayerNum(cutLayerNum);
        //cout <<"cutFig (" <<currX <<", " <<currY <<") (" <<currX+xSize <<"," <<currY+ySize <<") " <<cutLayer <<endl;

        unique_ptr<frShape> tmp(std::move(rect));
        cutFigs.push_back(std::move(tmp));

        currX += xSize + xCutSpacing;
      }
      currY += ySize + yCutSpacing;
    }
    currX -= xCutSpacing; // max cut X
    currY -= yCutSpacing; // max cut Y
    //cout <<"max x/y " <<currX <<" " <<currY <<endl;

    frTransform cutXform(-currX / 2 + xOffset, -currY / 2 + yOffset);
    for (auto &uShape: cutFigs) {
      auto rect = static_cast<frRect*>(uShape.get());
      //cout <<"orig " <<*rect <<endl;
      rect->move(cutXform);
      //cout <<"move " <<*rect <<endl;
    }

    unique_ptr<frShape> uBotFig = make_unique<frRect>();
    auto botFig = static_cast<frRect*>(uBotFig.get());
    unique_ptr<frShape> uTopFig = make_unique<frRect>();
    auto topFig = static_cast<frRect*>(uTopFig.get());

    frBox botBox(0 - xBotEnc, 0 - yBotEnc, currX + xBotEnc, currY + yBotEnc);
    frBox topBox(0 - xTopEnc, 0 - yTopEnc, currX + xTopEnc, currY + yTopEnc);

    frTransform botXform(-currX / 2 + xOffset + xBotOffset, -currY / 2 + yOffset + yBotOffset);
    frTransform topXform(-currX / 2 + xOffset + xTopOffset, -currY / 2 + yOffset + yTopOffset);
    botBox.transform(botXform);
    topBox.transform(topXform);

    botFig->setBBox(botBox);
    topFig->setBBox(topBox);
    botFig->setLayerNum(botLayerNum);
    topFig->setLayerNum(topLayerNum);

    // create via
    auto viaDef = make_unique<frViaDef>(via->name());
    viaDef->addLayer1Fig(uBotFig);
    viaDef->addLayer2Fig(uTopFig);
    for (auto &uShape: cutFigs) {
      viaDef->addCutFig(uShape);
    }
    parser.tech->addVia(viaDef);
  // RECT defined via
  } else {
    if (via->numPolygons()) {
      cout <<"Error: unsupport polygon in def via" <<endl;
      exit(1);
    }
    char* layerName;
    int xl;
    int yl;
    int xh;
    int yh;
    map<frLayerNum, set<int> > lNum2Int;
    for (int i = 0; i < via->numLayers(); ++i) {
      via->layer(i, &layerName, &xl, &yl, &xh, &yh);
      if (parser.tech->name2layer.find(layerName) == parser.tech->name2layer.end()) {
        if (parser.verbosity > -1) {
          cout <<"Warning: layer " <<layerName <<" is skipiped for " <<via->name() <<endl;
        }
        return 0;
      }
      auto layerNum = parser.tech->name2layer.at(layerName)->getLayerNum();
      lNum2Int[layerNum].insert(i);
      //cout <<"layerNum " <<layerNum <<" i " <<i <<endl;
    }
    if ((int)lNum2Int.size() != 3) {
      if (parser.verbosity > -1) {
        cout <<"Error: unsupported via" <<endl;
      }
      exit(1);
    }
    if (lNum2Int.begin()->first + 2 != (--lNum2Int.end())->first) {
      if (parser.verbosity > -1) {
        cout <<"Error: non-consecutive layers" <<endl;
      }
      exit(1);
    }
    auto viaDef = make_unique<frViaDef>(via->name());
    int cnt = 0;
    for (auto &[layerNum, intS]: lNum2Int) {
      for (auto i: intS) {
        via->layer(i, &layerName, &xl, &yl, &xh, &yh);
        if (enableOutput) {
          cout <<" + RECT " <<layerName <<" ( " <<xl <<" " <<yl <<" ) ( " <<xh <<" " <<yh <<" )" <<endl;
        }
        unique_ptr<frRect> pinFig = make_unique<frRect>();
        pinFig->setBBox(frBox(xl, yl, xh, yh));
        pinFig->setLayerNum(layerNum);
        unique_ptr<frShape> tmp(std::move(pinFig));
        switch(cnt) {
          case 0 :
            viaDef->addLayer1Fig(tmp);
            break;
          case 1 :
            viaDef->addCutFig(tmp);
            break;
          default:
            viaDef->addLayer2Fig(tmp);
            break;
        }
      }
      //for (int j = 0; j < via->numPolygons(i); ++j) {
      //  if (enableOutput) {
      //    cout <<"    POLYGON";
      //  }
      //  vector<frPoint> tmpPoints;
      //  for (int k = 0; k < via->getPolygon(i, j).numPoints; k++) {
      //    frCoord x = round(via->getPolygon(i, j).x[k] * parser.tech->getDBUPerUU());
      //    frCoord y = round(via->getPolygon(i, j).y[k] * parser.tech->getDBUPerUU());
      //    tmpPoints.push_back(frPoint(x, y));
      //    if (enableOutput) {
      //       cout <<" " <<x * 1.0 / parser.tech->getDBUPerUU() <<" "
      //                  <<y * 1.0 / parser.tech->getDBUPerUU();
      //    }
      //  }
      //  unique_ptr<frPolygon> pinFig = make_unique<frPolygon>();
      //  pinFig->setPoints(tmpPoints);
      //  pinFig->setLayerNum(layerNum);
      //  unique_ptr<frShape> tmp(std::move(pinFig));
      //  if (enableOutput) {
      //    cout <<" ;" <<endl;
      //  }
      //  switch(cnt) {
      //    case 0 :
      //      viaDef->addLayer1Fig(tmp);
      //      break;
      //    case 1 :
      //      viaDef->addCutFig(tmp);
      //      break;
      //    default:
      //      viaDef->addLayer2Fig(tmp);
      //      break;
      //  }
      //}
      cnt++;
    }
    if (enableOutput) {
      cout <<" ;" <<endl;
    }
    parser.tech->addVia(viaDef);
  }

  return 0;
}

int io::Parser::getDefComponents(defrCallbackType_e type, defiComponent* comp, defiUserData data) {
  auto& parser = *static_cast<io::Parser*>(data);
  //bool enableOutput = true;
  bool enableOutput = false;
  if ((type != defrComponentCbkType)) {
    cout <<"Type is not defrComponentCbkType!" <<endl;
    exit(1);
  }

  if (parser.design->name2refBlock.find(comp->name()) == parser.design->name2refBlock.end()) {
    if (parser.verbosity > -1) {
      cout <<"Error: library cell not found!" <<endl;
    }
    exit(1);
  }

  if (enableOutput) {
    cout <<"- " <<comp->id() <<" " <<comp->name() <<" + STATUS ( " <<comp->placementX()
         <<" " <<comp->placementY() <<" ) " <<comp->placementOrient() <<endl;
  }

  auto uInst = make_unique<frInst>();
  auto tmpInst = uInst.get();
  tmpInst->setId(parser.numInsts);
  parser.numInsts++;
  tmpInst->setName(comp->id());
  tmpInst->setOrigin(frPoint(comp->placementX(), comp->placementY()));
  tmpInst->setOrient(frOrientEnum(comp->placementOrient()));
  tmpInst->setRefBlock(parser.design->name2refBlock.at(comp->name()));
  for (auto &uTerm: tmpInst->getRefBlock()->getTerms()) {
    auto term = uTerm.get();
    unique_ptr<frInstTerm> instTerm = make_unique<frInstTerm>();
    instTerm->setId(parser.numTerms);
    parser.numTerms++;
    instTerm->addToInst(tmpInst);
    instTerm->addTerm(term);
    int pinCnt = term->getPins().size();
    instTerm->setAPSize(pinCnt);
    tmpInst->addInstTerm(instTerm);
  }
  for (auto &uBlk: tmpInst->getRefBlock()->getBlockages()) {
    auto blk = uBlk.get();
    unique_ptr<frInstBlockage> instBlk = make_unique<frInstBlockage>();
    instBlk->setId(parser.numBlockages);
    parser.numBlockages++;
    instBlk->addToInst(tmpInst);
    instBlk->addBlockage(blk);
    tmpInst->addInstBlockage(instBlk);
  }

  if (parser.tmpBlock->name2inst.find(comp->id()) != parser.tmpBlock->name2inst.end()) {
    if (parser.verbosity > -1) {
      cout <<"Error: same cell name!" <<endl;
    }
    exit(1);
  }
  parser.tmpBlock->addInst(uInst);
  if (parser.tmpBlock->insts.size() < 100000) {
    if (parser.tmpBlock->insts.size() % 10000 == 0) {
      cout <<"defIn read " <<parser.tmpBlock->insts.size() <<" components" <<endl;
    }
  } else {
    if (parser.tmpBlock->insts.size() % 100000 == 0) {
      cout <<"defIn read " <<parser.tmpBlock->insts.size() <<" components" <<endl;
    }
  }

  return 0;
}

int io::Parser::getDefString(defrCallbackType_e type, const char* str, defiUserData data) {
  //bool enableOutput = true;
  bool enableOutput = false;
  if ((type == defrDesignStartCbkType)) {
    auto &tmpBlock = ((io::Parser*)data)->tmpBlock;
    tmpBlock = make_unique<frBlock>();
    tmpBlock->setName(string(str));
    tmpBlock->trackPatterns.clear();
    tmpBlock->trackPatterns.resize(((io::Parser*)data)->tech->layers.size());
    if (enableOutput) {
      cout <<"DESIGN " <<tmpBlock->getName() <<" ;" <<endl;
    }
  }
  return 0;
}

int io::Parser::getDefVoid(defrCallbackType_e type, void* variable, defiUserData data) {
  //bool enableOutput = true;
  bool enableOutput = false;
  if ((type == defrDesignEndCbkType)) {
    ((io::Parser*)data)->tmpBlock->setId(0);
    ((io::Parser*)data)->design->setTopBlock(((io::Parser*)data)->tmpBlock);
    if (enableOutput) {
      cout <<"END DESIGN" <<endl;
    }
  }
  return 0;
}

int io::Parser::getDefDieArea(defrCallbackType_e type, defiBox* box, defiUserData data) {
  //bool enableOutput = true;
  bool enableOutput = false;
  if ((type != defrDieAreaCbkType)) {
    cout <<"Type is not defrDieAreaCbkType!" <<endl;
    exit(1);
  }
  //((io::Parser*)data)->tmpBlock->setBBox(frBox(box->xl(), box->yl(), box->xh(), box->yh()));
  vector<frBoundary> bounds;
  frBoundary bound;
  vector<frPoint> points;
  points.push_back(frPoint(box->xl(), box->yl()));
  points.push_back(frPoint(box->xh(), box->yl()));
  points.push_back(frPoint(box->xh(), box->yh()));
  points.push_back(frPoint(box->xl(), box->yh()));
  bound.setPoints(points);
  bounds.push_back(bound);
  ((io::Parser*)data)->tmpBlock->setBoundaries(bounds);
  if (enableOutput) {
    cout <<"DIEAREA ( " <<box->xl() <<" " <<box->yl() <<" ) ( " <<box->xh() <<" " <<box->yh() <<" ) ;" <<endl;
  }
  return 0;
}

//int FlexRoute::getDefInteger(defrCallbackType_e type, int number, defiUserData data) {
//  if (type == defrComponentStartCbkType) {
//    ((FlexRoute*)data)->comps = vector<Component>(((FlexRoute*)data)->numComps);
//  }
//  if (type == defrNetStartCbkType) {
//    ((FlexRoute*)data)->numNets = number;
//    ((FlexRoute*)data)->nets = vector<Net>(((FlexRoute*)data)->numNets);
//  }
//  if (type == defrSNetStartCbkType) {
//    cout << "special net count = " << number << endl;
//    ((FlexRoute*)data)->numSNets = number;
//    // ((FlexRoute*)data)->snets = vector<SNet>(number);
//  }
//  return 0;
//}

int io::Parser::getDefNets(defrCallbackType_e type, defiNet* net, defiUserData data) {
  auto& parser = *static_cast<io::Parser*>(data);
  bool enableOutput = false;
  // bool enableOutput = true;
  bool isSNet = false;

  if (type != defrNetCbkType && type != defrSNetCbkType) {
    cout <<"Type is not defr(S)NetCbkType!" <<endl;
    exit(1);
  }

  if (type == defrSNetCbkType) {
    //cout <<"Type is Special Net: " <<net->name() <<endl;
    //exit(1);
    isSNet = true;
  }

  unique_ptr<frNet> uNetIn = make_unique<frNet>(net->name());
  auto netIn = uNetIn.get();
  netIn->setId(parser.numNets);
  parser.numNets++;
  if (enableOutput) {
    cout <<"- " <<net->name();
  }
  for (int i = 0; i < net->numConnections(); i++) {
    if (enableOutput) {
      if (i % 4 == 0) {
        cout <<endl <<" ";
      }
      cout <<" ( " <<net->instance(i) <<" " <<net->pin(i) <<" )";
    }

    if (!strcmp(net->instance(i), "PIN")) {
      // IOs
      if (parser.tmpBlock->name2term.find(net->pin(i)) == parser.tmpBlock->name2term.end()) {
        if (parser.verbosity > -1) {
          cout <<"Error: term not found!" <<endl;
        }
        exit(1);
      }
      auto term = parser.tmpBlock->name2term[net->pin(i)]; // frTerm*
      term->addToNet(netIn);
      netIn->addTerm(term);
      // graph enablement
      auto termNode = make_unique<frNode>();
      termNode->setPin(term);
      termNode->setType(frNodeTypeEnum::frcPin);
      netIn->addNode(termNode);

    } else {
      // Instances
      if (!strcmp(net->instance(i), "*")) {
        for (auto &inst: parser.tmpBlock->getInsts()) {
          for (auto &uInstTerm: inst->getInstTerms()) {
            auto instTerm = uInstTerm.get();
            auto name = instTerm->getTerm()->getName();
            if (name == frString(net->pin(i))) {
              instTerm->addToNet(netIn);
              netIn->addInstTerm(instTerm);
              // graph enablement
              auto instTermNode = make_unique<frNode>();
              instTermNode->setPin(instTerm);
              instTermNode->setType(frNodeTypeEnum::frcPin);
              netIn->addNode(instTermNode);

              break;
            }
          }
        }
      } else {
        if (parser.tmpBlock->name2inst.find(net->instance(i)) == parser.tmpBlock->name2inst.end()) {
          if (parser.verbosity > -1) {
            cout <<"Error: component not found!" <<endl;
          }
          exit(1);
        }
        auto inst = parser.tmpBlock->name2inst[net->instance(i)]; //frInst*
        bool flag =   false;
        for (auto &uInstTerm: inst->getInstTerms()) {
          auto instTerm = uInstTerm.get();
          auto name = instTerm->getTerm()->getName();
          if (name == frString(net->pin(i))) {
            flag = true;
            instTerm->addToNet(netIn);
            netIn->addInstTerm(instTerm);
            // graph enablement
            auto instTermNode = make_unique<frNode>();
            instTermNode->setPin(instTerm);
            instTermNode->setType(frNodeTypeEnum::frcPin);
            netIn->addNode(instTermNode);

            break;
          }
        }
        if (!flag) {
          if (parser.verbosity > -1) {
            cout <<"Error: component pin not found!" <<endl;
          }
          exit(1);
        }
      }
    }
  }
  // read pre-route
  //cout << "Net " << net->name() << " has " << net->numWires() << " wires\n";
  //cout << "Net " << net->name() << " has " << net->numPaths() << " paths\n"; // no paths
  //cout << "Net " << net->name() << " has " << net->numVpins() << " vpins\n"; // no vpins

  // initialize
  string layerName   = "";
  string viaName     = "";
  string shape       = "";
  bool hasBeginPoint = false;
  bool hasEndPoint   = false;
  frCoord beginX     = -1;
  frCoord beginY     = -1;
  frCoord beginExt   = -1;
  frCoord endX       = -1;
  frCoord endY       = -1;
  frCoord endExt     = -1;
  bool hasRect       = false;
  frCoord left       = -1;
  frCoord bottom     = -1;
  frCoord right      = -1;
  frCoord top        = -1;
  frCoord width      = 0;
  for (int i = 0; i < (int)net->numWires(); i++) {
    defiWire* tmpWire = net->wire(i);
    //cout << "Wire " << i << "\n";
    //cout << "  Type: " << tmpWire->wireType() << endl;
    //cout << "  has " << tmpWire->numPaths() << " paths\n";

    if (enableOutput) {
       cout <<endl <<"  + " <<tmpWire->wireType();
    }
    // each path is a def line
    for (int j = 0; j < (int)tmpWire->numPaths(); j++) {
      defiPath* path     = tmpWire->path(j);
      path->initTraverse();
      // initialize
      layerName     = "";
      viaName       = "";
      shape         = "";
      hasBeginPoint = false;
      hasEndPoint   = false;
      beginX        = -1;
      beginY        = -1;
      beginExt      = -1;
      endX          = -1;
      endY          = -1;
      endExt        = -1;
      hasRect       = false;
      left          = -1;
      bottom        = -1;
      right         = -1;
      top           = -1;
      width         = 0;
      //cout <<"path here" <<endl;

      int pathId;
      while ((pathId = path->next()) != DEFIPATH_DONE) {
        //cout << "  pathId = " << pathId << endl;
        switch(pathId) {
          case DEFIPATH_LAYER:
            layerName = string(path->getLayer());
            if (parser.tech->name2layer.find(layerName) == parser.tech->name2layer.end()) {
              if (parser.verbosity > -1) {
                cout <<"Error: unsupported layer: " <<layerName <<endl;
              }
              //continue;
              exit(1);
            }
            if (enableOutput) {
              if (!j) {
                cout <<" " <<layerName;
              } else {
                cout <<endl <<"    NEW " <<layerName;
              }
            }
            break;
          case DEFIPATH_VIA:
            viaName = string(path->getVia());
            if (enableOutput) {
              cout <<" " <<viaName;
            }
            break;
          case DEFIPATH_WIDTH:
            width = path->getWidth();
            if (enableOutput) {
              cout <<" " <<width;
            }
            break;
          case DEFIPATH_POINT:
            if (!hasBeginPoint) {
              path->getPoint(&beginX, &beginY);
              if (enableOutput) {
                cout <<" ( " <<beginX <<" " <<beginY <<" )";
              }
              hasBeginPoint = true;
            } else {
              path->getPoint(&endX, &endY);
              if (enableOutput) {
                cout <<" ( " <<endX <<" " <<endY <<" )";
              }
              hasEndPoint = true;
            }
            break;
          case DEFIPATH_FLUSHPOINT:
            if (!hasBeginPoint) {
              path->getFlushPoint(&beginX, &beginY, &beginExt);
              if (enableOutput) {
                cout <<" ( " <<beginX <<" " <<beginY <<" " <<beginExt <<" )";
              }
              hasBeginPoint = true;
            } else {
              path->getFlushPoint(&endX, &endY, &endExt);
              if (enableOutput) {
                cout <<" ( " <<endX <<" " <<endY <<" " <<endExt <<" )";
              }
              hasEndPoint = true;
            }
            break;
          case DEFIPATH_SHAPE:
            shape = path->getShape();
            beginExt = 0;
            endExt = 0;
            if (enableOutput) {
              cout <<" + SHAPE " <<shape;
            }
            break;
          case DEFIPATH_RECT:
            path->getViaRect(&left, &bottom, &right, &top);
            if (enableOutput) {
              cout <<" RECT ( " <<left <<" " <<bottom <<" " <<right <<" " <<top <<" )";
            }
            hasRect = true;
            break;
          case DEFIPATH_VIRTUALPOINT:
            if (!hasBeginPoint) {
              path->getVirtualPoint(&beginX, &beginY);
              if (enableOutput) {
                cout <<" ( " <<beginX <<" " <<beginY <<" )";
              }
              hasBeginPoint = true;
            } else {
              path->getVirtualPoint(&endX, &endY);
              if (enableOutput) {
                cout <<" ( " <<endX <<" " <<endY <<" )";
              }
              hasEndPoint = true;
            }
            break;
          default : cout <<" net " <<net->name() <<" unknown pathId " <<pathId <<endl; break;
        }
      }

      auto layerNum = parser.tech->name2layer[layerName]->getLayerNum();
      // add rect
      if (hasRect) {
        //shared_ptr<frBlockObject> rect = make_shared<frRect>(); // incomplete
        // end steiner = frRect
        continue;
      }

      // add wire, currently do not consider extension
      if (hasEndPoint) {
        // route
        auto tmpP = make_unique<frPathSeg>();

        // avoid begin > end case
        if (beginX > endX || beginY > endY) {
          tmpP->setPoints(frPoint(endX, endY), frPoint(beginX, beginY));
          swap(beginExt, endExt);
        } else {
          tmpP->setPoints(frPoint(beginX, beginY), frPoint(endX, endY));
        }
        tmpP->addToNet(netIn);
        tmpP->setLayerNum(layerNum);

        width = (width) ? width : parser.tech->name2layer[layerName]->getWidth();
        auto defaultBeginExt = width / 2;
        auto defaultEndExt   = width / 2;

        frEndStyleEnum tmpBeginEnum;
        if (beginExt == -1) {
          tmpBeginEnum = frcExtendEndStyle;
        } else if (beginExt == 0) {
          tmpBeginEnum = frcTruncateEndStyle;
        } else {
          tmpBeginEnum = frcVariableEndStyle;
        }
        frEndStyle tmpBeginStyle(tmpBeginEnum);

        frEndStyleEnum tmpEndEnum;
        if (endExt == -1) {
          tmpEndEnum = frcExtendEndStyle;
        } else if (endExt == 0) {
          tmpEndEnum = frcTruncateEndStyle;
        } else {
          tmpEndEnum = frcVariableEndStyle;
        }
        frEndStyle tmpEndStyle(tmpEndEnum);

        frSegStyle tmpSegStyle;
        tmpSegStyle.setWidth(width);
        tmpSegStyle.setBeginStyle(tmpBeginStyle, tmpBeginEnum == frcExtendEndStyle ? defaultBeginExt : beginExt);
        tmpSegStyle.setEndStyle(tmpEndStyle, tmpEndEnum == frcExtendEndStyle ? defaultEndExt : endExt);
        tmpP->setStyle(tmpSegStyle);
        unique_ptr<frShape> tmpS(std::move(tmpP));
        netIn->addShape(tmpS);
      }

      // add via
      if (viaName != "") {
        if (parser.tech->name2via.find(viaName) == parser.tech->name2via.end()) {
          if (parser.verbosity > -1) {
            cout <<"Error: unsupported via: " <<viaName <<endl;
          }
        } else {
          frPoint p;
          if (hasEndPoint) {
            p.set(endX, endY);
          } else {
            p.set(beginX, beginY);
          }
          auto viaDef = parser.tech->name2via[viaName];
          auto tmpP = make_unique<frVia>(viaDef);
          tmpP->setOrigin(p);
          tmpP->addToNet(netIn);
          netIn->addVia(tmpP);
        }
      }
    } // end path
  } // end wire

  frNetEnum netType = frNetEnum::frcNormalNet;
  if (net->hasUse()) {
    string str(net->use());
    if (str == "SIGNAL") {
      ;
    } else if (str == "CLOCK") {
      netType = frNetEnum::frcClockNet;
    } else if (str == "POWER") {
      netType = frNetEnum::frcPowerNet;
    } else if (str == "GROUND") {
      netType = frNetEnum::frcGroundNet;
    } else {
      cout <<"Error: unsupported NET USE in def" <<endl;
      exit(1);
    }
    if (enableOutput) {
      cout <<" + USE " <<str <<endl;
    }
  }
  netIn->setType(netType);

  if (enableOutput) {
    cout <<endl <<" ;" <<endl;
  }

  //if (enableOutput) {
  //  cout <<net->name() <<endl;
  ////cout <<"numRect " <<net->numRectangles() <<endl; // rect always 0
  //}

  if (isSNet) {
    parser.tmpBlock->addSNet(uNetIn);
    if (parser.tmpBlock->snets.size() < 100000) {
      if (parser.tmpBlock->snets.size() % 10000 == 0) {
        cout <<"defIn read " <<parser.tmpBlock->snets.size() <<" snets" <<endl;
      }
    } else {
      if (parser.tmpBlock->snets.size() % 10000 == 0) {
        cout <<"defIn read " <<parser.tmpBlock->snets.size() <<" snets" <<endl;
      }
    }
  } else {
    parser.tmpBlock->addNet(uNetIn);
    if (parser.tmpBlock->nets.size() < 100000) {
      if (parser.tmpBlock->nets.size() % 10000 == 0) {
        cout <<"defIn read " <<parser.tmpBlock->nets.size() <<" nets" <<endl;
      }
    } else {
      if (parser.tmpBlock->nets.size() % 100000 == 0) {
        cout <<"defIn read " <<parser.tmpBlock->nets.size() <<" nets" <<endl;
      }
    }
  }

  return 0;
}

int io::Parser::getDefTerminals(defrCallbackType_e type, defiPin* term, defiUserData data) {
  auto& parser = *static_cast<io::Parser*>(data);
  bool enableOutput = false;
  //bool enableOutput = true;
  if (type != defrPinCbkType) {
    cout <<"Type is not defrPinCbkType!" <<endl;
    exit(1);
  }

  frTermEnum termType = frTermEnum::frcNormalTerm;

  if (term->hasUse()) {
    string str(term->use());
    if (str == "SIGNAL") {
      ;
    } else if (str == "CLOCK") {
      termType = frTermEnum::frcClockTerm;
    } else if (str == "POWER") {
      termType = frTermEnum::frcPowerTerm;
    } else if (str == "GROUND") {
      termType = frTermEnum::frcGroundTerm;
    } else {
      cout <<"Error: unsupported PIN USE in lef" <<endl;
      exit(1);
    }
    if (enableOutput) {
      cout <<"    USE " <<str <<" ;" <<endl;
    }
  }

  frTermDirectionEnum termDirection = frTermDirectionEnum::UNKNOWN;
  if (term->hasDirection()) {
    string str(term->direction());
    if (str == "INPUT") {
      termDirection = frTermDirectionEnum::INPUT;
    } else if (str == "OUTPUT") {
      termDirection = frTermDirectionEnum::OUTPUT;
    } else if (str == "OUTPUT TRISTATE") {
      // TODO: make tristate another property
      termDirection = frTermDirectionEnum::OUTPUT;
    } else if (str == "INOUT") {
      termDirection = frTermDirectionEnum::INOUT;
    } else if (str == "FEEDTHRU") {
      termDirection = frTermDirectionEnum::FEEDTHRU;
    } else {
      cout << "Error: unsupported term direction " << str << " in lef" << endl;
      exit(1);
    }
  }
  if (termDirection == frTermDirectionEnum::UNKNOWN) {
    cout << "Warning: DEF " << term->pinName() << " has no direction\n";
  }

  if (term->hasPort()) {
    cout <<"Error: multiple pin ports existing in DEF" <<endl;
    exit(1);
  } else {
    //cout <<"  pinName  = " <<term->pinName() <<endl;
    //cout <<"  hasLayer = " <<term->hasLayer() <<endl;
    //cout <<"  numLayer = " <<term->numLayer() <<endl;
    //cout <<"  numPolys = " <<term->numPolygons() <<endl;
    //cout <<"  numPorts = " <<term->numPorts() <<endl;

    // term
    auto uTermIn = make_unique<frTerm>(term->pinName());
    auto termIn = uTermIn.get();
    termIn->setId(parser.numTerms);
    parser.numTerms++;
    termIn->setType(termType);
    termIn->setDirection(termDirection);
    // term should add pin
    // pin
    auto pinIn  = make_unique<frPin>();
    pinIn->setId(0);
    //pinIn->setTerm(termIn);
    // pin should add pinFigs
    // term
    //frOrientEnum orient = frOrientEnum(term->orient());
    for (int i = 0; i < term->numLayer(); ++i) {
      //cout <<"  layerName= " <<term->layer(i) <<endl;
      string layer = term->layer(i);
      if (parser.tech->name2layer.find(layer) == parser.tech->name2layer.end()) {
        if (parser.verbosity > -1) {
          cout <<"Error: unsupported layer: " <<layer <<endl;
        }
        //continue;
        exit(1);
      }

      frLayerNum layerNum = parser.tech->name2layer[layer]->getLayerNum();
      frCoord xl = 0;
      frCoord yl = 0;
      frCoord xh = 0;
      frCoord yh = 0;
      term->bounds(i, &xl, &yl, &xh, &yh);
      // pinFig
      unique_ptr<frRect> pinFig = make_unique<frRect>();
      pinFig->setBBox(frBox(xl, yl, xh, yh));
      pinFig->addToPin(pinIn.get());
      pinFig->setLayerNum(layerNum);
      pinFig->move(frTransform(term->placementX(), term->placementY(), frOrientEnum(term->orient())));
      //cout <<"move" <<endl;
      frBox transformedBBox;
      pinFig->getBBox(transformedBBox);
      // pinFig completed
      // pin
      unique_ptr<frPinFig> uptr(std::move(pinFig));
      pinIn->addPinFig(uptr);
      // Rectangle pinFigRect(xl, yl, xh, yh);
      // std::cout << "Rect" << transformedBBox.left() << ", " << transformedBBox.bottom() << ", " << transformedBBox.right() << ", " << transformedBBox.top() << "\n";
      Rectangle pinFigRect(transformedBBox.left(), transformedBBox.bottom(), transformedBBox.right(), transformedBBox.top());
      pinIn->addLayerShape(layerNum, pinFigRect);
      // pin completed
    }
    // polygon
    for (int i = 0; i < term->numPolygons(); ++i) {
      //cout <<"  polyName= " <<term->polygonName(i) <<endl;
      string layer = term->polygonName(i);
      if (parser.tech->name2layer.find(layer) == parser.tech->name2layer.end()) {
        if (parser.verbosity > -1) {
          cout <<"Error: unsupported layer: " <<layer <<endl;
        }
        //continue;
        exit(1);
      }

      frLayerNum layerNum = parser.tech->name2layer[layer]->getLayerNum();
      auto polyPoints = term->getPolygon(i);
      frCollection<frPoint> tmpPoints;
      for (int j = 0; j < polyPoints.numPoints; j++) {
        tmpPoints.push_back(frPoint((polyPoints.x)[j], (polyPoints.y)[j]));
      }

      // pinFig
      unique_ptr<frPolygon> pinFig = make_unique<frPolygon>();
      pinFig->setPoints(tmpPoints);
      pinFig->addToPin(pinIn.get());
      pinFig->setLayerNum(layerNum);
      pinFig->move(frTransform(term->placementX(), term->placementY(), frOrientEnum(term->orient())));
      // pinFig completed
      // pin
      unique_ptr<frPinFig> uptr(std::move(pinFig));
      pinIn->addPinFig(uptr);
      Polygon pinFigPoly;
      frVector<Point> boostPolyPoints;
      frTransform tmpXform(term->placementX(), term->placementY(), frOrientEnum(term->orient()));
      for (auto &pt: tmpPoints) {
        pt.transform(tmpXform);
        boostPolyPoints.push_back(Point(pt.x(), pt.y()));
        // std::cout << pt.x() << " " << pt.y() << "\n";
      }
      boost::polygon::set_points(pinFigPoly, boostPolyPoints.begin(), boostPolyPoints.end());
      pinIn->addLayerShape(layerNum, pinFigPoly);
      // pin completed
    }
    termIn->addPin(pinIn);
    //cout <<"  placeXY  = (" <<term->placementX() <<"," <<term->placementY() <<")" <<endl;
    parser.tmpBlock->addTerm(uTermIn);
  }

  if (parser.tmpBlock->terms.size() % 1000 == 0) {
    cout <<"defIn read " <<parser.tmpBlock->terms.size() <<" pins" <<endl;
  }

  return 0;

}

int io::Parser::getDefTracks(defrCallbackType_e type, defiTrack* track, defiUserData data) {
  bool enableOutput = false;
  //bool enableOutput = true;
  if ((type != defrTrackCbkType)) {
    cout <<"Type is not defrTrackCbkType!" <<endl;
    exit(1);
  }

  if (enableOutput) {
    cout <<"TRACKS " <<track->macro() <<" " <<track->x()
         <<" DO " <<track->xNum() <<" STEP " <<track->xStep()
         <<" LAYER " <<track->layer(0) <<endl;
  }

  unique_ptr<frTrackPattern> tmpTrackPattern = make_unique<frTrackPattern>();
  if (((io::Parser*)data)->tech->name2layer.find(track->layer(0)) == ((io::Parser*)data)->tech->name2layer.end()) {
    cout <<"Error: cannot find layer: " <<track->layer(0) <<endl;
    exit(2);
  }
  tmpTrackPattern->setLayerNum(((io::Parser*)data)->tech->name2layer.at(track->layer(0))->getLayerNum());
  if (!strcmp(track->macro(), "X")) {
    tmpTrackPattern->setHorizontal(true);
  } else if (!strcmp(track->macro(), "Y")) {
    tmpTrackPattern->setHorizontal(false);
  } else {
    cout <<"Error: unsupporterd direction: " <<track->macro() <<endl;
    exit(2);
  }
  tmpTrackPattern->setStartCoord(track->x());
  tmpTrackPattern->setNumTracks(track->xNum());
  tmpTrackPattern->setTrackSpacing(track->xStep());
  ((io::Parser*)data)->tmpBlock->trackPatterns.at(tmpTrackPattern->getLayerNum()).push_back(std::move(tmpTrackPattern));
  //cout <<"here" <<endl;

  return 0;
}

int io::Parser::getDefUnits(defrCallbackType_e type, double number, defiUserData data) {
  //bool enableOutput = true;
  bool enableOutput = false;
  ((io::Parser*)data)->tmpBlock->setDBUPerUU(static_cast<frUInt4>(number));
  if (enableOutput) {
    cout <<"UNITS DISTANCE MICRONS " <<((io::Parser*)data)->tmpBlock->getDBUPerUU() <<" ;" <<endl;
  }
  return 0;
}

void io::Parser::readDef(const string& path) {
  FILE* f;
  int res;

  defrInit();
  defrReset();

  defrInitSession(1);

  defrSetUserData((defiUserData)this);

  defrSetDesignCbk(getDefString);
  defrSetDesignEndCbk(getDefVoid);
  defrSetDieAreaCbk(getDefDieArea);
  defrSetUnitsCbk(getDefUnits);
  defrSetTrackCbk(getDefTracks);
  defrSetComponentCbk(getDefComponents);
  defrSetPinCbk(getDefTerminals);
  //defrSetSNetStartCbk(getDefInteger);
  defrSetSNetCbk(getDefNets);
  defrSetNetCbk(getDefNets);
  defrSetAddPathToNet();
  defrSetViaCbk(getDefVias);
  defrSetBlockageCbk(getDefBlockages);

  // debug
  // exit(1);

  if ((f = fopen(path.c_str(),"r")) == 0) {
    cout <<"Couldn't open def file" <<endl;
    exit(2);
  }

  res = defrRead(f, path.c_str(), (defiUserData)this, 1);
  if (res != 0) {
    cout <<"DEF parser returns an error!" <<endl;
    exit(2);
  }
  fclose(f);

  //numPins = readPinCnt;

  defrClear();

  // add fake nets for floating PG
  addFakeNets();
}

void io::Parser::addFakeNets() {
  // add VSS fake net
  auto vssFakeNet = make_unique<frNet>(string("frFakeVSS"));
  vssFakeNet->setType(frNetEnum::frcGroundNet);
  vssFakeNet->setIsFake(true);
  design->getTopBlock()->addFakeSNet(vssFakeNet);
  // add VDD fake net
  auto vddFakeNet = make_unique<frNet>(string("frFakeVDD"));
  vddFakeNet->setType(frNetEnum::frcPowerNet);
  vddFakeNet->setIsFake(true);
  design->getTopBlock()->addFakeSNet(vddFakeNet);
}
