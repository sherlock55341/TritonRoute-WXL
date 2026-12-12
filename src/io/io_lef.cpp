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

int io::Parser::getLefMacros(lefrCallbackType_e type, lefiMacro* macro, lefiUserData data) {
  //bool enableOutput = true;
  bool enableOutput = false;
  if ((type != lefrMacroCbkType)) {
    cout <<"Type is not lefrMacroCbkType!" <<endl;
    exit(2);
  }

  frCoord originX = round(macro->originX() * ((io::Parser*)data)->tech->getDBUPerUU());
  frCoord originY = round(macro->originY() * ((io::Parser*)data)->tech->getDBUPerUU());
  frCoord sizeX   = round(macro->sizeX()   * ((io::Parser*)data)->tech->getDBUPerUU());
  frCoord sizeY   = round(macro->sizeY()   * ((io::Parser*)data)->tech->getDBUPerUU());
  if (enableOutput) {
    cout <<"  ORIGIN " <<originX * 1.0 / ((io::Parser*)data)->tech->getDBUPerUU() <<" "
                       <<originY * 1.0 / ((io::Parser*)data)->tech->getDBUPerUU() <<" ;" <<endl;
    cout <<"  SIZE   " <<sizeX   * 1.0 / ((io::Parser*)data)->tech->getDBUPerUU() <<" "
                       <<sizeY   * 1.0 / ((io::Parser*)data)->tech->getDBUPerUU() <<" ;" <<endl;
  }
  vector<frBoundary> bounds;
  frBoundary bound;
  vector<frPoint> points;
  points.push_back(frPoint(originX, originY));
  points.push_back(frPoint(sizeX,   originY));
  points.push_back(frPoint(sizeX,   sizeY));
  points.push_back(frPoint(originX, sizeY));
  bound.setPoints(points);
  bounds.push_back(bound);
  //((io::Parser*)data)->tmpBlock->setBBox(frBox(originX, originY, sizeX, sizeY));
  ((io::Parser*)data)->tmpBlock->setBoundaries(bounds);

  if (enableOutput) {
    if (macro->hasClass()) {
      std::cout << macro->macroClass() << "\n";
    }
  }
  if (macro->hasClass()) {
    if (strcmp(macro->macroClass(), "CORE") == 0) {
      ((io::Parser*)data)->tmpBlock->setMacroClass(MacroClassEnum::CORE);
    } else if (strcmp(macro->macroClass(), "CORE TIEHIGH") == 0) {
      ((io::Parser*)data)->tmpBlock->setMacroClass(MacroClassEnum::CORE_TIEHIGH);
    } else if (strcmp(macro->macroClass(), "CORE TIELOW") == 0) {
      ((io::Parser*)data)->tmpBlock->setMacroClass(MacroClassEnum::CORE_TIELOW);
    } else if (strcmp(macro->macroClass(), "CORE WELLTAP") == 0) {
      ((io::Parser*)data)->tmpBlock->setMacroClass(MacroClassEnum::CORE_WELLTAP);
    } else if (strcmp(macro->macroClass(), "CORE SPACER") == 0) {
      ((io::Parser*)data)->tmpBlock->setMacroClass(MacroClassEnum::CORE_SPACER);
    } else if (strcmp(macro->macroClass(), "CORE ANTENNACELL") == 0) {
      ((io::Parser*)data)->tmpBlock->setMacroClass(MacroClassEnum::CORE_ANTENNACELL);
    } else if (strcmp(macro->macroClass(), "COVER") == 0) {
      ((io::Parser*)data)->tmpBlock->setMacroClass(MacroClassEnum::COVER);
    } else if (strcmp(macro->macroClass(), "ENDCAP PRE") == 0) {
      ((io::Parser*)data)->tmpBlock->setMacroClass(MacroClassEnum::ENDCAP_PRE);
    } else if (strcmp(macro->macroClass(), "BLOCK") == 0) {
      ((io::Parser*)data)->tmpBlock->setMacroClass(MacroClassEnum::BLOCK);
    } else if (strcmp(macro->macroClass(), "PAD") == 0) {
      ((io::Parser*)data)->tmpBlock->setMacroClass(MacroClassEnum::PAD);
    } else if (strcmp(macro->macroClass(), "RING") == 0) {
      ((io::Parser*)data)->tmpBlock->setMacroClass(MacroClassEnum::RING);
    } else if (strcmp(macro->macroClass(), "PAD POWER") == 0) {
      ((io::Parser*)data)->tmpBlock->setMacroClass(MacroClassEnum::PAD_POWER);
    } else if (strcmp(macro->macroClass(), "PAD SPACER") == 0) {
      ((io::Parser*)data)->tmpBlock->setMacroClass(MacroClassEnum::PAD_SPACER);
    } else if (strcmp(macro->macroClass(), "ENDCAP BOTTOMLEFT") == 0) {
      ((io::Parser*)data)->tmpBlock->setMacroClass(MacroClassEnum::ENDCAP_BOTTOMLEFT);
    } else {
      cout << "Warning: unknown macroClass " << macro->macroClass() << ", skipped macroClass property\n";
    }
  }

  return 0;
}

int io::Parser::getLefPins(lefrCallbackType_e type, lefiPin* pin, lefiUserData data) {
  auto& parser = *static_cast<io::Parser*>(data);
  bool enableOutput = false;
  //bool enableOutput = true;
  if (type != lefrPinCbkType) {
    cout <<"Type is not lefrPinCbkType!" <<endl;
    exit(1);
  }

  // term
  unique_ptr<frTerm>         uTerm = make_unique<frTerm>(pin->name());
  auto term = uTerm.get();
  term->setId(parser.numTerms);
  parser.numTerms++;
  // term should add pin
  // instTerm
  //shared_ptr<frInstTerm> instTerm = make_shared<frInstTerm>();
  //instTerm->addToInst(((FlexRoute*)data)->tmpMacro);
  //instTerm->addTerm(term);
  // instTerm creation completed

  // inst
  parser.tmpBlock->addTerm(uTerm);
  // inst completed

  if (enableOutput) {
    cout <<"  PIN " <<pin->name() <<endl;
  }

  frTermEnum termType = frTermEnum::frcNormalTerm;
  if (pin->hasUse()) {
    string str(pin->use());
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
  term->setType(termType);

  frTermDirectionEnum termDirection = frTermDirectionEnum::UNKNOWN;
  if (pin->hasDirection()) {
    string str(pin->direction());
    if (str == "INPUT") {
      termDirection = frTermDirectionEnum::INPUT;
    } else if (str == "OUTPUT") {
      termDirection = frTermDirectionEnum::OUTPUT;
    } else if (str == "OUTPUT TRISTATE") {
      // TODO: add separate flag for TRISTATE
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
    cout << "Warning: LEF " << parser.tmpBlock->getName() << "/" <<pin->name() << " has no direction, setting to INPUT...\n";
    termDirection = frTermDirectionEnum::INPUT;
  }
  term->setDirection(termDirection);

  int numPorts = pin->numPorts();
  int numItems = 0;
  int itemType = 0;
  // cout <<"pin->numPorts: " <<numPorts <<endl;
  for (int i = 0; i < numPorts; ++i) {
    numItems = pin->port(i)->numItems();
    // cout <<"pin->ports(" <<i <<")->numItems: " <<numItems <<endl;
    if (enableOutput) {
      cout <<"    PORT" <<endl;
    }

    // pin
    auto pinIn = make_unique<frPin>();
    pinIn->setId(i);
    //pinIn->setTerm(term);
    // pin should add pinFigs

    // term

    frLayerNum layerNum = -1;
    for (int j = 0; j < numItems; ++j) {
      itemType = pin->port(i)->itemType(j);
      if (itemType == lefiGeomLayerE) {
        string layer = pin->port(i)->getLayer(j);
        if (parser.tech->name2layer.find(layer) == parser.tech->name2layer.end()) {
          if (parser.verbosity > 1) {
            cout <<"Warning: layer " <<layer <<" is skipped for " <<parser.tmpBlock->getName() <<"/" <<pin->name() <<endl;
          }
          layerNum = -1;
          continue;
        }

        layerNum = parser.tech->name2layer.at(layer)->getLayerNum();
        //cout <<"  layer: " <<pin->port(i)->getLayer(j) <<endl;
        if (enableOutput) {
          cout <<"    LAYER " <<layer <<" ;" <<endl;
        }
        //cout <<"    LAYERNUM " <<layerNum <<" ;" <<endl;
      } else if (itemType == lefiGeomRectE) {
        if (layerNum == -1) {
          continue;
        }
        frCoord xl = round(pin->port(i)->getRect(j)->xl * parser.tech->getDBUPerUU());
        frCoord yl = round(pin->port(i)->getRect(j)->yl * parser.tech->getDBUPerUU());
        frCoord xh = round(pin->port(i)->getRect(j)->xh * parser.tech->getDBUPerUU());
        frCoord yh = round(pin->port(i)->getRect(j)->yh * parser.tech->getDBUPerUU());

        // pinFig
        //shared_ptr<frPinFig> pinFig = make_shared<frRect>();
        unique_ptr<frRect> pinFig = make_unique<frRect>();
        pinFig->setBBox(frBox(xl, yl, xh, yh));
        pinFig->addToPin(pinIn.get());
        pinFig->setLayerNum(layerNum);
        // pinFig completed
        // pin
        unique_ptr<frPinFig> uptr(std::move(pinFig));
        pinIn->addPinFig(uptr);
        Rectangle pinFigRect(xl, yl, xh, yh);
        // std::cout << "(" << xl << ", " << yl << ") -- (" << xh << ", " << yh << ")\n";
        pinIn->addLayerShape(layerNum, pinFigRect);
        // pin completed

        if (enableOutput) {
          cout <<"      RECT " <<xl * 1.0 / parser.tech->getDBUPerUU() <<" "
                               <<yl * 1.0 / parser.tech->getDBUPerUU() <<" "
                               <<xh * 1.0 / parser.tech->getDBUPerUU() <<" "
                               <<yh * 1.0 / parser.tech->getDBUPerUU() <<" ;" <<endl;
        }

      } else if (itemType == lefiGeomPolygonE) {
        if (layerNum == -1) {
          continue;
        }
        //Polygon polygon;
        if (enableOutput) {
          cout <<"      POLYGON";
        }
        frCollection<frPoint> tmpPoints;
        for (int k = 0; k < pin->port(i)->getPolygon(j)->numPoints; k++) {
          frCoord x = round(pin->port(i)->getPolygon(j)->x[k] * parser.tech->getDBUPerUU());
          frCoord y = round(pin->port(i)->getPolygon(j)->y[k] * parser.tech->getDBUPerUU());
          tmpPoints.push_back(frPoint(x, y));
          if (enableOutput) {
             cout <<" " <<x * 1.0 / parser.tech->getDBUPerUU() <<" "
                        <<y * 1.0 / parser.tech->getDBUPerUU();
          }
        }
        // pinFig
        unique_ptr<frPolygon> pinFig = make_unique<frPolygon>();
        pinFig->setPoints(tmpPoints);
        pinFig->addToPin(pinIn.get());
        pinFig->setLayerNum(layerNum);
        // pinFig completed
        // pin
        unique_ptr<frPinFig> uptr(std::move(pinFig));
        pinIn->addPinFig(uptr);
        Polygon pinFigPoly;
        frVector<Point> boostPolyPoints;
        for (auto &pt: tmpPoints) {
          boostPolyPoints.push_back(Point(pt.x(), pt.y()));
          // std::cout << pt.x() << " " << pt.y() << "\n";
        }
        boost::polygon::set_points(pinFigPoly, boostPolyPoints.begin(), boostPolyPoints.end());
        pinIn->addLayerShape(layerNum, pinFigPoly);
        // pin completed

        if (enableOutput) {
          cout <<" ;" <<endl;
        }
      } else {
        if (parser.verbosity > -1) {
          cout <<"Error: unsupported lefiGeometries in getLefPins!" <<endl;
        }
        continue;
        // exit(2);
      }
      //cout <<"  enum: " <<pin->port(i)->itemType(j) <<endl;
    }
    term->addPin(pinIn);
    // term completed
    if (enableOutput) {
      cout <<"    END" <<endl;
    }
  }
  if (enableOutput) {
    cout <<"  END " <<pin->name() <<endl;
  }

  return 0;
}

int io::Parser::getLefObs(lefrCallbackType_e type, lefiObstruction* obs, lefiUserData data) {
  auto& parser = *static_cast<io::Parser*>(data);
  //bool enableOutput = true;
  bool enableOutput = false;

  if (type != lefrObstructionCbkType) {
    cout <<"Type is not lefrObstructionCbkType!" <<endl;
    exit(1);
  }

  //vector<unique_ptr<frBlockage> > blks;
  //frPin* pin = make_unique<frPin>():

  if (enableOutput) {
    cout <<"  OBS" <<endl;
  }

  auto geometry = obs->geometries();
  int numItems  = geometry->numItems();

  // blockage
  auto blkIn = make_unique<frBlockage>();
  blkIn->setId(parser.numBlockages);
  parser.numBlockages++;
  // pin
  auto pinIn = make_unique<frPin>();
  pinIn->setId(0);

  string layer = "";
  frLayerNum layerNum = -1;
  for (int i = 0; i < numItems; ++i) {
    if (geometry->itemType(i) == lefiGeomLayerE) {
      layer = geometry->getLayer(i);
      if (parser.tech->name2layer.find(layer) != parser.tech->name2layer.end()) {
        layerNum = parser.tech->name2layer[layer]->getLayerNum();
      } else {
        if (parser.verbosity > 2) {
          cout <<"Warning: layer " <<geometry->getLayer(i) <<" is skipped for " <<parser.tmpBlock->getName() <<"/OBS" <<endl;
        }
        layerNum = -1;
        continue;
      }
      if (enableOutput) {
        cout <<"    LAYER " <<layer <<" ;" <<endl;
      }
    } else if (geometry->itemType(i) == lefiGeomRectE) {
      if (layerNum == -1) {
        // cout <<"Warning: OBS on undefined layer " <<" is skipped... " <<endl;
        continue;
      }
      auto rect = geometry->getRect(i);
      frCoord xl = round(rect->xl * parser.tech->getDBUPerUU());
      frCoord yl = round(rect->yl * parser.tech->getDBUPerUU());
      frCoord xh = round(rect->xh * parser.tech->getDBUPerUU());
      frCoord yh = round(rect->yh * parser.tech->getDBUPerUU());
      // pinFig
      unique_ptr<frRect> pinFig = make_unique<frRect>();
      pinFig->setBBox(frBox(xl, yl, xh, yh));
      pinFig->addToPin(pinIn.get());
      pinFig->setLayerNum(layerNum);
      // pinFig completed
      // pin
      unique_ptr<frPinFig> uptr(std::move(pinFig));
      pinIn->addPinFig(uptr);
      Rectangle pinFigRect(xl, yl, xh, yh);
      // std::cout << "(" << xl << ", " << yl << ") -- (" << xh << ", " << yh << ")\n";
      pinIn->addLayerShape(layerNum, pinFigRect);
      // pin completed
      if (enableOutput) {
        cout <<"      RECT " <<rect->xl <<" " <<rect->yl <<" " <<rect->xh <<" " <<rect->yh <<" ;" <<endl;
      }
    } else if (geometry->itemType(i) == lefiGeomPolygonE) {
      if (layerNum == -1) {
        // cout <<"Warning: OBS on undefined layer " <<" is skipped... " <<endl;
        continue;
      }
      std::vector<frPoint> tmpPoints;
      for (int k = 0; k < geometry->getPolygon(i)->numPoints; k++) {
        frCoord x = round(geometry->getPolygon(i)->x[k] * parser.tech->getDBUPerUU());
        frCoord y = round(geometry->getPolygon(i)->y[k] * parser.tech->getDBUPerUU());
        tmpPoints.push_back(frPoint(x, y));
        if (enableOutput) {
           cout <<" " <<x * 1.0 / parser.tech->getDBUPerUU() <<" "
                      <<y * 1.0 / parser.tech->getDBUPerUU();
        }
      }
      // pinFig
      unique_ptr<frPolygon> pinFig = make_unique<frPolygon>();
      pinFig->setPoints(tmpPoints);
      pinFig->addToPin(pinIn.get());
      pinFig->setLayerNum(layerNum);
      // pinFig completed
      // pin
      unique_ptr<frPinFig> uptr(std::move(pinFig));
      pinIn->addPinFig(uptr);
      Polygon pinFigPoly;
      std::vector<Point> boostPolyPoints;
      for (auto &pt: tmpPoints) {
        boostPolyPoints.push_back(Point(pt.x(), pt.y()));
        // std::cout << pt.x() << " " << pt.y() << "\n";
      }
      boost::polygon::set_points(pinFigPoly, boostPolyPoints.begin(), boostPolyPoints.end());
      pinIn->addLayerShape(layerNum, pinFigPoly);
      // pin completed
    } else if (geometry->itemType(i) == lefiGeomLayerMinSpacingE) {
      if (layerNum == -1) {
        // cout <<"Warning: OBS on undefined layer " <<" is skipped... " <<endl;
        continue;
      }
      frCoord x = round(geometry->getLayerMinSpacing(i) * parser.tech->getDBUPerUU());
      if (enableOutput) {
         cout <<"      MINSPACING " <<x * 1.0 / parser.tech->getDBUPerUU() <<" ;" <<endl;
      }
      //blkIn->setSpacing(layerNum, x);
    } else if (geometry->itemType(i) == lefiGeomLayerRuleWidthE) {
      if (layerNum == -1) {
        // cout <<"Warning: OBS on undefined layer " <<" is skipped... " <<endl;
        continue;
      }
      frCoord x = round(geometry->getLayerRuleWidth(i) * parser.tech->getDBUPerUU());
      if (enableOutput) {
         cout <<"      DESIGNRULEWIDTH " <<x * 1.0 / parser.tech->getDBUPerUU() <<" ;" <<endl;
      }
      //blkIn->setDesignRuleWidth(layerNum, x);
    } else {
      if (parser.verbosity > -1) {
        cout <<"Error: unsupported lefiGeometries in getLefObs" <<endl;
      }
      continue;
    }
  }
  if (enableOutput) {
    cout <<"  END" <<endl;
  }
  blkIn->setPin(pinIn);
  parser.tmpBlock->addBlockage(blkIn);
  return 0;
}

int io::Parser::getLefString(lefrCallbackType_e type, const char* str, lefiUserData data) {
  //bool enableOutput = true;
  bool enableOutput = false;
  if (type == lefrMacroBeginCbkType) {
    auto &tmpBlock = ((io::Parser*)data)->tmpBlock;
    tmpBlock = make_unique<frBlock>();
    tmpBlock->setName(string(str));
    if (enableOutput) {
      cout <<"MACRO " <<tmpBlock->getName() <<endl;
    }
  } else if (type == lefrMacroEndCbkType) {
    auto &tmpBlock = ((io::Parser*)data)->tmpBlock;
    tmpBlock->setId(((io::Parser*)data)->numRefBlocks + 1);
    if (enableOutput) {
      cout <<"END " <<tmpBlock->getName() <<" " <<((io::Parser*)data)->numRefBlocks + 1 <<endl;
    }
    ((io::Parser*)data)->design->addRefBlock(((io::Parser*)data)->tmpBlock);
    ((io::Parser*)data)->numRefBlocks++;
    ((io::Parser*)data)->numTerms     = 0;
    ((io::Parser*)data)->numBlockages = 0;
  } else {
    cout <<"Type is not supported!" <<endl;
    // exit(2);
  }
  return 0;
}

int io::Parser::getLefUnits(lefrCallbackType_e type, lefiUnits* units, lefiUserData data) {
  //bool enableOutput = true;
  bool enableOutput = false;
  ((io::Parser*)data)->tech->setDBUPerUU(frUInt4(units->databaseNumber()));
  if (enableOutput) {
    cout <<"DATABASE MICRONS " <<((io::Parser*)data)->tech->getDBUPerUU() <<endl;
  }
  return 0;
}

int io::Parser::getLefUseMinSpacing(lefrCallbackType_e type, lefiUseMinSpacing* spacing, lefiUserData data) {
  if (!strcmp(spacing->name(), "OBS")) {
    const bool enabled = spacing->value() != 0;
    static_cast<io::Parser*>(data)->tech->setUseMinSpacingForObstructions(enabled);
    cout << "USEMINSPACING OBS " << (enabled ? "ON" : "OFF") << endl;
  }
  return 0;
}

int io::Parser::getLefManufacturingGrid(lefrCallbackType_e type, double number, lefiUserData data) {
  //bool enableOutput = true;
  bool enableOutput = false;
  ((io::Parser*)data)->tech->setManufacturingGrid(frUInt4(round(number * ((io::Parser*)data)->tech->getDBUPerUU())));
  if (enableOutput) {
    cout <<"MANUFACTURINGGRID " <<number <<endl;
  }
  return 0;
}

int io::Parser::getLefVias(lefrCallbackType_e type, lefiVia* via, lefiUserData data) {
  auto& parser = *static_cast<io::Parser*>(data);
  bool enableOutput = false;
  // bool enableOutput = true;
  if (type != lefrViaCbkType) {
    cout <<"Type is not lefrViaCbkType!" <<endl;
    // exit(1);
  }
  if (enableOutput) {
    cout <<"VIA " <<via->name();
    if (via->hasDefault()) {
      cout <<" DEFAULT";
    }
    cout <<endl;
  }
  if (via->numLayers() != 3) {
    if (parser.verbosity > -1) {
      cout <<"Error: unsupported via" <<endl;
    }
    exit(1);
  }
  map<frLayerNum, int> lNum2Int;
  for (int i = 0; i < via->numLayers(); ++i) {
    if (parser.tech->name2layer.find(via->layerName(i)) == parser.tech->name2layer.end()) {
      if (parser.verbosity > -1) {
        cout <<"Warning: layer " <<via->layerName(i) <<" is skipiped for " <<via->name() <<endl;
      }
      return 0;
    }
    lNum2Int[parser.tech->name2layer.at(via->layerName(i))->getLayerNum()] = i;
  }
  //for (auto &m: lNum2Int) {
  //  cout <<"print " <<m.first <<" " <<m.second <<endl;
  //}
  if (lNum2Int.begin()->first + 2 != (--lNum2Int.end())->first) {
    if (parser.verbosity > -1) {
      cout <<"Error: non-consecutive layers" <<endl;
    }
    exit(1);
  }

  auto viaDef = make_unique<frViaDef>(via->name());
  if (via->hasDefault()) {
    viaDef->setDefault(1);
  }
  int cnt = 0;
  for (auto &m: lNum2Int) {
    int i = m.second;
    if (enableOutput) {
      cout <<"  LAYER " <<via->layerName(i) <<" ;" <<endl;
    }
    //auto layerNum = ((FlexRoute*)data)->layers[via->layerName(i)]->getLayerNum();
    auto layerNum = m.first;
    for (int j = 0; j < via->numRects(i); ++j) {
      frCoord xl = round(via->xl(i, j) * parser.tech->getDBUPerUU());
      frCoord yl = round(via->yl(i, j) * parser.tech->getDBUPerUU());
      frCoord xh = round(via->xh(i, j) * parser.tech->getDBUPerUU());
      frCoord yh = round(via->yh(i, j) * parser.tech->getDBUPerUU());
      unique_ptr<frRect> pinFig = make_unique<frRect>();
      pinFig->setBBox(frBox(xl, yl, xh, yh));
      pinFig->setLayerNum(layerNum);
      unique_ptr<frShape> tmp(std::move(pinFig));
      if (enableOutput) {
        cout <<"    RECT "   <<xl * 1.0 / parser.tech->getDBUPerUU() <<" "
                             <<yl * 1.0 / parser.tech->getDBUPerUU() <<" "
                             <<xh * 1.0 / parser.tech->getDBUPerUU() <<" "
                             <<yh * 1.0 / parser.tech->getDBUPerUU() <<" ;" <<endl;
      }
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
    for (int j = 0; j < via->numPolygons(i); ++j) {
      if (enableOutput) {
        cout <<"    POLYGON";
      }
      vector<frPoint> tmpPoints;
      for (int k = 0; k < via->getPolygon(i, j).numPoints; k++) {
        frCoord x = round(via->getPolygon(i, j).x[k] * parser.tech->getDBUPerUU());
        frCoord y = round(via->getPolygon(i, j).y[k] * parser.tech->getDBUPerUU());
        tmpPoints.push_back(frPoint(x, y));
        if (enableOutput) {
           cout <<" " <<x * 1.0 / parser.tech->getDBUPerUU() <<" "
                      <<y * 1.0 / parser.tech->getDBUPerUU();
        }
      }
      unique_ptr<frPolygon> pinFig = make_unique<frPolygon>();
      pinFig->setPoints(tmpPoints);
      pinFig->setLayerNum(layerNum);
      unique_ptr<frShape> tmp(std::move(pinFig));
      if (enableOutput) {
        cout <<" ;" <<endl;
      }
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
    cnt++;
  }
  if (enableOutput) {
    cout <<"END " <<via->name() <<endl;
  }

  // add via class information
  auto cutLayerNum = viaDef->getCutLayerNum();
  auto cutLayer    = parser.tech->getLayer(cutLayerNum);
  int cutClassIdx = -1;
  frLef58CutClass *cutClass = nullptr;

  for (auto &cutFig: viaDef->getCutFigs()) {
    if (cutFig->typeId() == frcRect) {
      frBox box;
      cutFig->getBBox(box);
      auto width  = box.width();
      auto length = box.length();
      cutClassIdx = cutLayer->getCutClassIdx(width, length);
      if (cutClassIdx != -1) {
        cutClass = cutLayer->getCutClass(cutClassIdx);
        break;
      }
    }
  }

  if (cutClass) {
    viaDef->setCutClass(cutClass);
    viaDef->setCutClassIdx(cutClassIdx);
  }

  // if (cutLayer->hasLef58CutClassConstraint()) {
    // bool getCutClass = false;
    // for (auto &cutClass: cutLayer->getLef58CutClassConstraint()->getCutClasses()) {
    //   //int  numCut = 0;
    //   bool flag   = true;
    //   for (auto &cutFig: viaDef->getCutFigs()) {
    //     if (cutFig->typeId() == frcRect) {
    //       frBox box;
    //       cutFig->getBBox(box);
    //       auto width  = box.right() - box.left();
    //       auto height = box.top() - box.bottom();
    //       if (min(width, height) != cutClass->getViaWidth()) {
    //         flag = false;
    //         //break;
    //       } else if (max(width, height) != cutClass->getViaLength()) {
    //         flag = false;
    //         //break;
    //       }
    //     } else {
    //       flag = false;
    //       cout <<"Warning: cut shape is not a rectable / does not have a cut class" <<endl;
    //       //break;
    //     }
    //     //numCut++;
    //   }
    //   //if (flag && numCut == (int)cutClass->getNumCut()) {
    //   if (flag) {
    //     viaDef->setCutClass(cutClass);
    //     //cout <<"CUTCLASS " <<cutClass->getName() <<endl;
    //     getCutClass = true;
    //   }
    // }
    // if (!getCutClass) {
    //   cout <<"Warning: no cut class available for via " <<viaDef->getName() <<endl;
    // }
  // }

  // if (viaDef->getName() == string("A4_0_50_0_50_HV_Ax")) {
  //   cout << "@@@ adding A4_0_50_0_50_HV_Ax " << viaDef->getCutLayerNum() <<"\n";
  // }
  parser.tech->addVia(viaDef);
  return 0;
}

int io::Parser::getLefViaRules(lefrCallbackType_e type, lefiViaRule* viaRule, lefiUserData data) {
  auto& parser = *static_cast<io::Parser*>(data);
  bool enableOutput = false;
  //bool enableOutput = true;
  if (type != lefrViaRuleCbkType) {
    cout <<"Type is not lefrViaRuleCbkType!" <<endl;
    // exit(1);
  }
  if (enableOutput) {
    cout <<"VIARULE " <<viaRule->name();
    if (viaRule->hasGenerate()) {
      cout <<" GENERATE";
    } else {
      cout <<"Error: getLefViaRules does not support non-generate rules" <<endl;
      exit(1);
    }
    if (viaRule->hasDefault()) {
      cout <<" DEFAULT";
    }
    cout <<endl;
  }
  if (viaRule->numLayers() != 3) {
    if (parser.verbosity > -1) {
      cout <<"Error: unsupported via" <<endl;
    }
    exit(1);
  }
  map<frLayerNum, int> lNum2Int;
  for (int i = 0; i < viaRule->numLayers(); ++i) {
    auto viaRuleLayer = viaRule->layer(i);
    if (parser.tech->name2layer.find(viaRuleLayer->name()) == parser.tech->name2layer.end()) {
      if (parser.verbosity > -1) {
        cout <<"Warning: layer " <<viaRuleLayer->name() <<" is skipiped for " <<viaRule->name() <<endl;
      }
      return 0;
    }
    lNum2Int[parser.tech->name2layer.at(viaRuleLayer->name())->getLayerNum()] = i;
  }
  if (lNum2Int.begin()->first + 2!= (--lNum2Int.end())->first) {
    if (parser.verbosity > -1) {
      cout <<"Error: non-consecutive layers" <<endl;
    }
    exit(1);
  }

  if (!viaRule->hasGenerate()) {
    cout <<"Error: getLefViaRules does not support non-generate rules" <<endl;
    exit(1);
  }
  auto viaRuleGen = make_unique<frViaRuleGenerate>(viaRule->name());
  if (viaRule->hasDefault()) {
    viaRuleGen->setDefault(1);
  }
  int cnt = 0;
  for (auto &[lNum, i]: lNum2Int) {
    auto viaRuleLayer = viaRule->layer(i);
    if (enableOutput) {
      cout <<"  LAYER " <<viaRuleLayer->name() <<" ;" <<endl;
    }
    if (viaRuleLayer->hasEnclosure()) {
      frCoord x = round(viaRuleLayer->enclosureOverhang1() * parser.tech->getDBUPerUU());
      frCoord y = round(viaRuleLayer->enclosureOverhang2() * parser.tech->getDBUPerUU());
      frPoint enc(x, y);
      switch(cnt) {
        case 0:
          viaRuleGen->setLayer1Enc(enc);
          break;
        case 1:
          cout <<"Error: getViaRuleGenerates cutLayer cannot have overhands" <<endl;
          break;
        default:
          viaRuleGen->setLayer2Enc(enc);
          break;
      }
      if (enableOutput) {
        cout <<"    ENCLOSURE " <<viaRuleLayer->enclosureOverhang1() <<" " <<viaRuleLayer->enclosureOverhang1() <<" ;" <<endl;
      }
    }
    if (viaRuleLayer->hasRect()) {
      frCoord xl = round(viaRuleLayer->xl() * parser.tech->getDBUPerUU());
      frCoord yl = round(viaRuleLayer->yl() * parser.tech->getDBUPerUU());
      frCoord xh = round(viaRuleLayer->xh() * parser.tech->getDBUPerUU());
      frCoord yh = round(viaRuleLayer->yh() * parser.tech->getDBUPerUU());
      frBox box(xl, yl, xh, yh);
      switch(cnt) {
        case 0:
          cout <<"Error: getViaRuleGenerates botLayer cannot have rect" <<endl;
          break;
        case 1:
          viaRuleGen->setCutRect(box);
          break;
        default:
          cout <<"Error: getViaRuleGenerates topLayer cannot have rect" <<endl;
          break;
      }
      if (enableOutput) {
        cout <<"    RECT " <<viaRuleLayer->xl() <<" "
                           <<viaRuleLayer->yl() <<" "
                           <<viaRuleLayer->xh() <<" "
                           <<viaRuleLayer->yh()
                           <<" ;" <<endl;
      }
    }
    if (viaRuleLayer->hasSpacing()) {
      frCoord x = round(viaRuleLayer->spacingStepX() * parser.tech->getDBUPerUU());
      frCoord y = round(viaRuleLayer->spacingStepY() * parser.tech->getDBUPerUU());
      frPoint pt(x, y);
      switch(cnt) {
        case 0:
          cout <<"Error: getViaRuleGenerates botLayer cannot have spacing" <<endl;
          break;
        case 1:
          viaRuleGen->setCutSpacing(pt);
          break;
        default:
          cout <<"Error: getViaRuleGenerates topLayer cannot have spacing" <<endl;
          break;
      }
      if (enableOutput) {
        cout <<"    SPACING " <<viaRuleLayer->spacingStepX() <<" BY " <<viaRuleLayer->spacingStepY() <<" ;" <<endl;
      }
    }
    cnt++;
  }

  parser.tech->addViaRuleGenerate(viaRuleGen);
  return 0;
}

void io::Parser::readLef(const string& path) {
  FILE* f;
  int res;

  lefrInitSession(1);

  lefrSetUserData ((lefiUserData)this);

  lefrSetMacroCbk(getLefMacros);
  lefrSetMacroBeginCbk(getLefString);
  lefrSetMacroEndCbk(getLefString);
  lefrSetUnitsCbk(getLefUnits);
  lefrSetManufacturingCbk(getLefManufacturingGrid);
  lefrSetUseMinSpacingCbk(getLefUseMinSpacing);
  lefrSetPinCbk(getLefPins);
  lefrSetObstructionCbk(getLefObs);
  lefrSetLayerCbk(getLefLayers);
  lefrSetViaCbk(getLefVias);
  lefrSetViaRuleCbk(getLefViaRules);

  if ((f = fopen(path.c_str(),"r")) == 0) {
    cout <<"Couldn't open lef file" <<endl;
    exit(2);
  }

  res = lefrRead(f, path.c_str(), (lefiUserData)this);
  if (res != 0) {
    cout <<"LEF parser returns an error!" <<endl;
    exit(2);
  }
  fclose(f);

  lefrClear();
}
