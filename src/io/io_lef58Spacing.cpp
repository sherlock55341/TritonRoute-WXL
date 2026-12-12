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

int io::Parser::readParallelRunLengthTable(void *data, frLayer* tmpLayer, const string &sIn) {
  //bool enableOutput = true;
  bool enableOutput = false;
  if (enableOutput) {
    cout <<endl <<"  SPACINGTABLE" <<endl;
    cout <<"  PARALLELRUNLENGTH";
  }

  bool    isWrongDirection    = false;
  bool    isSameMask          = false;

  bool    exceptEol           = false;
  frCoord eolWidth            = 0;

  //bool    hasExcludeSpacing   = false; // per WIDTH
  frCoord lowExcludeSpacing   = 0;
  frCoord highExcludeSpacing  = 0;

  // 2d spacing table
  frCollection<frCoord> rowVals, colVals;
  frCollection<frCollection<frCoord> > tblVals;
  frCollection<frCoord> tblRowVals;

  // except within
  map<frCoord, pair<frCoord, frCoord> > ewVals;

  int stage = 0;

  istringstream istr(sIn);
  string word;
  while (istr >> word) {
    if (word == string("WRONGDIRECTION")) {
      //isWrongDirection = true;
      if (enableOutput) {
        cout <<" WRONGDIRECTION";
      }
    } else if (word == string("SAMEMASK")) {
      isSameMask = true;
      if (enableOutput) {
        cout <<" SAMEMASK";
      }
    } else if (word == string("EXCEPTEOL")) {
      //exceptEol = true;
      double tmp;
      if (istr >> tmp) {
        //eolWidth = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
        if (enableOutput) {
          cout <<" EXCEPTEOL " <<tmp;
        }
      } else {
        cout <<"Error: getLef58SpacingTable_parallelRunLength" <<endl;
      }
    } else if (word == string("EXCEPTWITHIN")) {
      //hasExcludeSpacing = true;
      if (enableOutput) {
        cout <<" EXCEPTWITHIN";
      }
      double tmp;
      if (istr >> tmp) {
        lowExcludeSpacing = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
        if (enableOutput) {
          cout <<" " <<tmp;
        }
      } else {
        cout <<"Error: getLef58SpacingTable_parallelRunLength" <<endl;
      }
      if (istr >> tmp) {
        highExcludeSpacing = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
        if (enableOutput) {
          cout <<" " <<tmp;
        }
      } else {
        cout <<"Error: getLef58SpacingTable_parallelRunLength" <<endl;
      }
      ewVals[rowVals.size()-1] = make_pair(lowExcludeSpacing, highExcludeSpacing);
    } else if (word == string("WIDTH")) {
      if (tblRowVals.size()) {
        tblVals.push_back(tblRowVals);
        tblRowVals.clear();
      }
      //hasExcludeSpacing   = false;
      stage = 1;
      double tmp;
      if (istr >> tmp) {
        rowVals.push_back(frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU())));
        if (enableOutput) {
          cout <<endl <<"  WIDTH " <<tmp;
        }
      } else {
        cout <<"Error: getLef58SpacingTable_parallelRunLength" <<endl;
      }
    } else if (word == string(";")) {
      if (stage == 1 && tblRowVals.size()) {
        tblVals.push_back(tblRowVals);
        tblRowVals.clear();
      }
      if (enableOutput) {
        cout <<" ;";
      }
    } else {
      // get length
      if (stage == 0) {
        colVals.push_back(frCoord(round(stod(word) * ((io::Parser*)data)->tech->getDBUPerUU())));
        if (enableOutput) {
          cout <<" " <<word;
        }
      }
      if (stage == 1) {
        tblRowVals.push_back(frCoord(round(stod(word) * ((io::Parser*)data)->tech->getDBUPerUU())));
        if (enableOutput) {
          cout <<" " <<word;
        }
      }
      //if (stage == 0) {
      //  rowVals.push_back(frCoord(round(stod(word) * ((io::Parser*)data)->tech->getDBUPerUU())));
      //  cout <<"pushed back row value " <<word <<endl;
      //}
    }
  }

  string rowName("WIDTH");
  string colName("PARALLELRUNLENGTH");
  shared_ptr<fr2DLookupTbl<frCoord, frCoord, frCoord> > prlTbl = make_shared<
    fr2DLookupTbl<frCoord, frCoord, frCoord> >(rowName, rowVals, colName, colVals, tblVals);
  shared_ptr<frLef58SpacingTableConstraint> spacingTableConstraint = make_shared<frLef58SpacingTableConstraint>(prlTbl, ewVals);
  spacingTableConstraint->setWrongDirection(isWrongDirection);
  spacingTableConstraint->setSameMask(isSameMask);
  if (exceptEol) {
    spacingTableConstraint->setEolWidth(eolWidth);
  }

  ((io::Parser*)data)->tech->addConstraint(spacingTableConstraint);
  tmpLayer->addConstraint(spacingTableConstraint);

  return 0;
}

int io::Parser::getLef58SpacingTable(void *data, frLayer* tmpLayer, const string &sIn) {
  //bool enableOutput = true;
  bool enableOutput = false;
  if (enableOutput) {
    cout <<endl <<"  PROPERTY LEF58_SPACINGTABLE \"";
  }
  istringstream istr(sIn);
  string word;
  stringstream ss;

  string keyword;
  while (istr >> word) {
    if (word == string("SPACINGTABLE")) {
      ss.str("");
    } else if (word == string("PARALLELRUNLENGTH")) {
      //cout <<"found PARALLELRUNLENGTH" <<endl;
      keyword = "PARALLELRUNLENGTH";
    } else if (word == string(";")) {
      ss <<" " <<word;
      if (keyword == string("PARALLELRUNLENGTH")) {
        readParallelRunLengthTable(data, tmpLayer, ss.str());
      }
      //cout <<"found ;" <<endl;
    } else {
      //cout <<"found " <<word <<endl;
      ss <<" " <<word;
    }
  }
  //cout <<ss.str() <<endl;
  if (enableOutput) {
    cout <<"\" ;" <<endl;
  }

  return 0;
}

namespace {
// A keyword can interrupt an optional numeric suffix. MINLENGTH belongs to
// PARALLELEDGE only while that clause is active.
class LineEndReader {
 public:
  LineEndReader(const string& text, frUInt4 dbuPerUnit) : input(text), scale(dbuPerUnit) {}

  shared_ptr<frLef58SpacingEndOfLineConstraint> read() {
    string word;
    while (input >> word) {
      if (!readKeyword(word)) {
        readSuffix(word);
      }
    }
    if (unsupported) {
      return nullptr;
    }
    rule->setEol(space, width, exactWidth);
    rule->setWithinConstraint(within);
    if (length) {
      length->setLength(maxLength, lengthValue, twoSides);
      within->setMaxMinLengthConstraint(length);
    }
    return rule;
  }

 private:
  enum class Clause { base, within, endToEnd, extension, parallelEdge };

  frCoord dbu(double value) const {
    return static_cast<frCoord>(round(value * scale));
  }

  frCoord distance() {
    double value;
    if (input >> value) {
      return dbu(value);
    }
    cout << "Error: getLef58Spacing_eolSpace" << endl;
    return 0;
  }

  bool readKeyword(const string& word) {
    if (word == "WITHIN") {
      within->setEolWithin(distance());
      clause = Clause::within;
      return true;
    }
    if (word == "ENDTOEND") {
      if (!end) {
        end = make_shared<frLef58SpacingEndOfLineWithinEndToEndConstraint>();
        within->setEndToEndConstraint(end);
      }
      end->setEndToEndSpace(distance());
      clause = Clause::endToEnd;
      return true;
    }
    if (word == "PARALLELEDGE") {
      readParallelEdge();
      clause = Clause::parallelEdge;
      return true;
    }
    if (!readBaseOption(word)) {
      return false;
    }
    clause = Clause::base;
    return true;
  }

  bool readBaseOption(const string& word) {
    if (word == "SPACING") {
      space = distance();
    } else if (word == "ENDOFLINE") {
      width = distance();
    } else if (word == "EXACTWIDTH") {
      exactWidth = true;
    } else if (word == "WRONGDIRSPACING") {
      rule->setWrongDirSpace(distance());
    } else if (word == "OPPOSITEWIDTH") {
      within->setOppositeWidth(distance());
    } else if (word == "SAMEMASK") {
      within->setSameMask(true);
    } else if (word == "MAXLENGTH" || (word == "MINLENGTH" && clause != Clause::parallelEdge)) {
      length = make_shared<frLef58SpacingEndOfLineWithinMaxMinLengthConstraint>();
      maxLength = word == "MAXLENGTH";
      lengthValue = distance();
    } else if (word == "TWOSIDES") {
      twoSides = true;
    } else if (word == "EXCEPTEXACTWIDTH" || word == "FILLCONCAVECORNER"
               || word == "ENDPRLSPACING" || word == "EQUALRECTWIDTH" || word == "ENCLOSECUT") {
      unsupported = true;
    } else {
      // WITHCUT ends the previous suffix but leaves the rule in effect.
      return word == "WITHCUT" || word == ";";
    }
    return true;
  }

  void readSuffix(const string& word) {
    switch (clause) {
      case Clause::within:
        within->setWrongDirWithin(dbu(stod(word)));
        clause = Clause::base;
        break;
      case Clause::endToEnd:
        readEndOption(word);
        break;
      case Clause::extension:
        // Without a second distance, setExtension already supplied the default.
        clause = Clause::endToEnd;
        if (word == "OTHERENDWIDTH") {
          readEndOption(word);
        } else {
          end->setExtension(end->getExtension(), dbu(stod(word)));
        }
        break;
      case Clause::parallelEdge:
        readParallelOption(word);
        break;
      case Clause::base:
        break;
    }
  }

  void readEndOption(const string& word) {
    if (word == "EXTENSION") {
      end->setExtension(distance());
      clause = Clause::extension;
    } else if (word == "OTHERENDWIDTH") {
      end->setOtherEndWidth(distance());
    } else {
      const auto oneCut = dbu(stod(word));
      end->setCutSpace(oneCut, distance());
    }
  }

  void readParallelEdge() {
    if (!edge) {
      edge = make_shared<frLef58SpacingEndOfLineWithinParallelEdgeConstraint>();
      within->setParallelEdgeConstraint(edge);
    }
    string word;
    if (!(input >> word)) {
      cout << "Error: getLef58Spacing_eolSpace" << endl;
      return;
    }
    const bool subtract = word == "SUBTRACTEOLWIDTH";
    if (subtract) {
      edge->setSubtractEolWidth(true);
    }
    const auto spacing = subtract ? distance() : dbu(stod(word));
    frCoord parallelWithin = 0;
    if (input >> word) {
      if (word == "WITHIN") {
        parallelWithin = distance();
      } else {
        cout << "Error: getLef58Spacing_eolSpace" << endl;
      }
    }
    edge->setPar(spacing, parallelWithin);
  }

  void readParallelOption(const string& word) {
    if (word == "PRL") {
      edge->setPrl(distance());
    } else if (word == "MINLENGTH") {
      edge->setMinLength(distance());
    } else if (word == "TWOEDGES") {
      edge->setTwoEdges(true);
    } else if (word == "SAMEMETAL") {
      edge->setSameMetal(true);
    } else if (word == "NONEOLCORNERONLY") {
      edge->setNonEolCornerOnly(true);
    } else if (word == "PARALLELSAMEMASK") {
      edge->setParallelSameMask(true);
    }
  }

  istringstream input;
  const frUInt4 scale;
  Clause clause = Clause::base;
  bool unsupported = false;
  frCoord space = 0;
  frCoord width = 0;
  bool exactWidth = false;
  bool maxLength = false;
  frCoord lengthValue = 0;
  bool twoSides = false;
  shared_ptr<frLef58SpacingEndOfLineConstraint> rule = make_shared<frLef58SpacingEndOfLineConstraint>();
  shared_ptr<frLef58SpacingEndOfLineWithinConstraint> within =
      make_shared<frLef58SpacingEndOfLineWithinConstraint>();
  shared_ptr<frLef58SpacingEndOfLineWithinEndToEndConstraint> end;
  shared_ptr<frLef58SpacingEndOfLineWithinParallelEdgeConstraint> edge;
  shared_ptr<frLef58SpacingEndOfLineWithinMaxMinLengthConstraint> length;
};
}  // namespace

int io::Parser::getLef58Spacing_endOfLineWithin(void* data, frLayer* layer, const string& text) {
  auto* tech = static_cast<io::Parser*>(data)->tech;
  auto rule = LineEndReader(text, tech->getDBUPerUU()).read();
  if (rule) {
    tech->addConstraint(rule);
    layer->lef58SpacingEndOfLineConstraints.push_back(rule);
  }
  return 0;
}

int io::Parser::getLef58Spacing(void* data, frLayer* layer, const string& property) {
  istringstream input(property);
  string word;
  string statement;
  bool lineEnd = false;
  bool unsupported = false;
  while (input >> word) {
    if (word == "SPACING") {
      statement = word;
      lineEnd = false;
      unsupported = false;
      continue;
    }
    statement += " ";
    statement += word;
    if (word == "ENDOFLINE") {
      lineEnd = true;
    } else if (word == "EOLPERPENDICULAR" || word == "AREA" || word == "LAYER"
               || word == "NOTCHLENGTH" || word == "NOTCHSPAN" || word == "CONVEXCORNERS") {
      lineEnd = false;
    } else if (word == "TOCONCAVECORNER" || word == "TONOTCHLENGTH") {
      unsupported = true;
    } else if (word == ";" && lineEnd && !unsupported) {
      getLef58Spacing_endOfLineWithin(data, layer, statement);
    }
  }
  return 0;
}

// only support GF14 related content
int io::Parser::getLef58MinStep(void *data, frLayer* tmpLayer, const string &sIn) {
  bool enableOutput = true;
  if (enableOutput) {
    cout << endl << "  PROPERTY LEF58_MINSTEP \n";
  }

  bool isSkip = false;
  istringstream istr(sIn);
  string word;

  frCoord minStepLength = -1;
  int maxEdges = -1;
  frCoord minAdjLength = -1;
  frCoord eolWidth = -1;

  while (istr >> word) {
    if (word == string("MINSTEP")) {
      isSkip = false;
      double tmp;
      if (istr >> tmp) {
        minStepLength = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
      } else {
        isSkip = true;
      }
    } else if (word == string("MAXEDGES")) {
      int tmp;
      if (istr >> tmp) {
        maxEdges = tmp;
      } else {
        isSkip = true;
      }
    } else if (word == string("MINADJACENTLENGTH")) {
      double tmp;
      if (istr >> tmp) {
        minAdjLength = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
      } else {
        isSkip = true;
      }
    } else if (word == string("NOBETWEENEOL")) {
      double tmp;
      if (istr >> tmp) {
        eolWidth = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
      } else {
        isSkip = true;
      }
    } else if (word == ";") {
      if (!isSkip) {
        auto con = make_unique<frLef58MinStepConstraint>();
        con->setMinStepLength(minStepLength);
        con->setMaxEdges(maxEdges);
        con->setMinAdjacentLength(minAdjLength);
        con->setEolWidth(eolWidth);
        tmpLayer->addLef58MinStepConstraint(con.get());
        unique_ptr<frConstraint> lef58MinStepTempPtr = std::move(con);
        ((io::Parser*)data)->tech->addUConstraint(lef58MinStepTempPtr);
        // cout << "Adding lef58MinStep con for layer " << tmpLayer->getName() << "\n";
      } else {
        cout << "Warning: unsupported LEF58_MINSTEP rule branch...\n";
        cout << sIn << endl;
      }
    } else {
      isSkip = true;
    }
  }

  return 0;
}

int io::Parser::getLef58RightWayOnGridOnly(void *data, frLayer* tmpLayer, const string &sIn) {
  // bool enableOutput = true;
  bool enableOutput = false;
  bool checkMask = false;
  if (enableOutput) {
    cout << endl << "  PROPERTY LEF58_RIGHTWAYONGRIDONLY \"";
  }
  istringstream istr(sIn);
  string word;
  while (istr >> word) {
    if (word == string("RIGHTWAYONGRIDONLY")) {
      if (enableOutput) {
        cout << "RIGHTWAYONGRIDONLY ";
      }
    } else if (word == string("CHECKMASK")) {
      if (enableOutput) {
        cout << "CHECKMASK ";
      }
      checkMask = true;
    } else if (word == string(";")) {
      if (enableOutput) {
        cout << " ;";
      }
    }
  }
  if (enableOutput) {
    cout << "\" ;" << endl;
  }
  auto rightWayOnGridOnlyConstraint = make_unique<frLef58RightWayOnGridOnlyConstraint>(checkMask);
  tmpLayer->setLef58RightWayOnGridOnlyConstraint(rightWayOnGridOnlyConstraint.get());
  unique_ptr<frConstraint> rightWayOnGridOnlyTempPtr = std::move(rightWayOnGridOnlyConstraint);
  ((io::Parser*)data)->tech->addUConstraint(rightWayOnGridOnlyTempPtr);
  return 0;
}

int io::Parser::getLef58RectOnly(void *data, frLayer* tmpLayer, const string &sIn) {
  // bool enableOutput = true;
  bool enableOutput = false;
  bool exceptNonCorePins = false;
  if (enableOutput) {
    cout << endl << "  PROPERTY LEF58_RECTONLY \"";
  }
  istringstream istr(sIn);
  string word;
  while (istr >> word) {
    if (word == string("RECTONLY")) {
      if (enableOutput) {
        cout << "RECTONLY ";
      }
    } else if (word == string("EXCEPTNONCOREPINS")) {
      if (enableOutput) {
        cout << "EXCEPTNONCOREPINS ";
      }
      exceptNonCorePins = true;
    } else if (word == string(";")) {
      if (enableOutput) {
        cout << " ;";
      }
    }
  }
  if (enableOutput) {
    cout << "\" ;" << endl;
  }
  auto rectOnlyConstraint = make_unique<frLef58RectOnlyConstraint>(exceptNonCorePins);
  tmpLayer->setLef58RectOnlyConstraint(rectOnlyConstraint.get());
  unique_ptr<frConstraint> rectOnlyTempPtr = std::move(rectOnlyConstraint);
  ((io::Parser*)data)->tech->addUConstraint(rectOnlyTempPtr);
  return 0;
}

int io::Parser::getLef58CornerSpacing(void *data, frLayer *tmpLayer, const string &stringIn) {
  istringstream istr(stringIn);
  string word;

  int numSpacingEntry = 0;

  // bool hasCornerSpacing = false;

  bool hasConvexCorner    = false;
  bool hasSameMask        = false;
  bool hasCornerOnly      = false;
  frUInt4 within          = 0;
  bool hasExceptEol       = false;
  bool hasEdgeLength      = false;
  bool hasIncludeLShape   = false;
  bool hasExceptJogLength = false;
  frUInt4 eolWidth        = 0;
  frUInt4 length          = 0;

  bool hasConcaveCorner     = false;
  bool hasMinLength         = false;
  frUInt4 minLength         = 0;
  bool hasExceptNotch       = false;
  bool hasExceptNotchLength = false;
  frUInt4 notchLength       = -1;

  bool hasExceptSameNet   = false;
  bool hasExceptSameMetal = false;

  // bool hasWidthSpacing = false;
  std::vector< std::vector<frUInt4> > widthSpacing;
  std::vector<frUInt4> tmpWidthSpacing;
  bool hasSameXY = true;

  bool doCornerSpacing = false;
  bool doConvexCorner  = false;
  bool doConcaveCorner = false;
  bool doWidthSpacing  = false;

  // check whether has notchLength specified
  istringstream testIstr(stringIn);
  while (testIstr >> word) {
    if (word == "EXCEPTNOTCH") {
      std::string tempNotchLength;
      std::string::size_type sz;
      testIstr >> tempNotchLength;
      try {
        std::stod(tempNotchLength, &sz);
        hasExceptNotchLength = true;
      }
      catch (std::exception& e) {
        hasExceptNotchLength = false;
      }
      break;
    }
  }

  while (istr >> word) {
    //cout <<" " <<word;

    if (word == ";") {
      doCornerSpacing = false;
      doConvexCorner  = false;
      doConcaveCorner = false;
      doWidthSpacing  = false;
      continue;
    }

    if (!doCornerSpacing && word == "CORNERSPACING") {
      doCornerSpacing = true;
      // hasCornerSpacing = true;
      // cout <<"CORNERSPACING";
      continue;
    }
    if (doCornerSpacing &&  word == "CONVEXCORNER") {
      doConvexCorner  = true;
      hasConvexCorner = true;
      doConcaveCorner = false;
      doWidthSpacing  = false;
      // cout <<endl <<"  CONVEXCORNER";
      continue;
    }
    if (doCornerSpacing &&  word == "CONCAVECORNER") {
      doConvexCorner  = false;
      doConcaveCorner = true;
      hasConcaveCorner = true;
      doWidthSpacing  = false;
      // cout <<endl <<"  CONCAVECORNER";
      continue;
    }

    if (doCornerSpacing &&  word == "EXCEPTSAMENET") {
      doConvexCorner  = false;
      doConcaveCorner = false;
      doWidthSpacing  = false;
      hasExceptSameNet   = true;
      // cout <<endl <<"  EXCEPTSAMENET";
      continue;
    }

    if (doCornerSpacing &&  word == "EXCEPTSAMEMETAL") {
      doConvexCorner  = false;
      doConcaveCorner = false;
      doWidthSpacing  = false;
      hasExceptSameMetal = true;
      // cout <<endl <<"  EXCEPTSAMEMETAL";
      continue;
    }

    if (doCornerSpacing &&  word == "WIDTH") {
      doConvexCorner  = false;
      doConcaveCorner = false;
      doWidthSpacing  = true;
      // hasWidthSpacing = true;
      if (!tmpWidthSpacing.empty()) {
        widthSpacing.push_back(tmpWidthSpacing);
        if (numSpacingEntry == 0) {
          numSpacingEntry = std::min(int(tmpWidthSpacing.size()), 3);
        } else {
          if (numSpacingEntry != (int)tmpWidthSpacing.size()) {
            cout << "Error: LEF58_CORNERSPACING rule not well defined, please check..." << endl;
            return 1;
          }
        }
      }
      tmpWidthSpacing.clear();
      // cout <<endl <<"  WIDTH";
      continue;
    }

    if (doConvexCorner && word == "SAMEMASK") {
      hasSameMask = true;
      // cout <<" SAMEMASK";
    }
    if (doConvexCorner && word == "CORNERONLY") {
      hasCornerOnly = true;
      double tmpWithin;
      istr >> tmpWithin;
      within = round(tmpWithin * ((io::Parser*)data)->tech->getDBUPerUU());
      // cout <<endl <<"    CORNERONLY " <<within * 1.0 / ((io::Parser*)data)->tech->getDBUPerUU();
    }

    if (doConvexCorner && word == "EXCEPTEOL") {
      hasExceptEol = true;
      double tmpEolWidth;
      istr >> tmpEolWidth;
      eolWidth = round(tmpEolWidth * ((io::Parser*)data)->tech->getDBUPerUU());
      // cout <<endl <<"    EXCEPTEOL " <<eolWidth * 1.0 / ((io::Parser*)data)->tech->getDBUPerUU();
    }

    if (doConcaveCorner && hasExceptEol && word == "EXCEPTJOGLENGTH") {
      hasExceptJogLength = true;
      double tmpLength;
      istr >> tmpLength;
      length = round(tmpLength * ((io::Parser*)data)->tech->getDBUPerUU());
      // cout << " EXCEPTJOGLENGTH " << length * 1.0 / ((io::Parser*)data)->tech->getDBUPerUU();
    }

    if (doConcaveCorner && hasExceptEol && hasExceptJogLength && word == "EDGELENGTH") {
      hasEdgeLength = true;
      // cout << " EDGELENGTH" << endl;
    }

    if (doConcaveCorner && hasExceptEol && hasExceptJogLength && word == "INCLUDELSHAPE") {
      hasIncludeLShape = true;
      // cout << " INCLUDELSHAPE"  << endl;
    }

    if (doConcaveCorner && word == "MINLENGTH") {
      hasMinLength = true;
      double tmpMinLength;
      istr >> tmpMinLength;
      minLength = round(tmpMinLength * ((io::Parser*)data)->tech->getDBUPerUU());
      // cout <<endl <<"    MINLENGTH " <<minLength * 1.0 / ((io::Parser*)data)->tech->getDBUPerUU();
    }
    if (doConcaveCorner && word == "EXCEPTNOTCH") {
      hasExceptNotch = true;
      if (hasExceptNotchLength) {
        double tmpNotchLength;
        istr >> tmpNotchLength;
        notchLength = round(tmpNotchLength * ((io::Parser*)data)->tech->getDBUPerUU());
        // cout <<endl <<"    EXCEPTNOTCH " <<notchLength * 1.0 / ((io::Parser*)data)->tech->getDBUPerUU();
      } else {
        // cout <<endl <<"    EXCEPTNOTCH ";
      }
    }

    if (doWidthSpacing &&  word == "SPACING") {
      // cout <<" SPACING";
      continue;
    }

    if (doWidthSpacing &&  word != "SPACING") {
      frUInt4 tmp = round(stod(word) * ((io::Parser*)data)->tech->getDBUPerUU());
      tmpWidthSpacing.push_back(tmp);
      // cout <<" " <<tmp * 1.0 / ((io::Parser*)data)->tech->getDBUPerUU();
      continue;
    }

  }

  if (!tmpWidthSpacing.empty()) {
    widthSpacing.push_back(tmpWidthSpacing);
  }

  if (numSpacingEntry == 3) {
    hasSameXY = false;
  }

  // cout << endl << " numSpacingEntry = " << numSpacingEntry << endl;

  // create 1D lookup table
  std::string widthName("WIDTH");
  std::vector<frCoord> widths;
  std::vector<std::pair<frCoord, frCoord> > spacings;
  for (int i = 0; i < (int)widthSpacing.size(); i++) {
    widths.push_back(widthSpacing[i][0]);
    if (numSpacingEntry == 3) {
      spacings.push_back(std::make_pair(widthSpacing[i][1], widthSpacing[i][2]));
    } else {
      spacings.push_back(std::make_pair(widthSpacing[i][1], widthSpacing[i][1]));
    }
  }
  fr1DLookupTbl<frCoord, std::pair<frCoord, frCoord> > cornerSpacingTbl(widthName, widths, spacings);
  // cout << std::min(cornerSpacingTbl.findMin().first, cornerSpacingTbl.findMin().second)
  //      << " " << std::max(cornerSpacingTbl.findMax().first, cornerSpacingTbl.findMax().second) << "\n";

  unique_ptr<frConstraint> uCon = make_unique<frLef58CornerSpacingConstraint>(cornerSpacingTbl);
  auto rptr = static_cast<frLef58CornerSpacingConstraint*>(uCon.get());
  if (hasConvexCorner) {
    rptr->setCornerType(frCornerTypeEnum::CONVEX);
    rptr->setSameMask(hasSameMask);
    if (hasCornerOnly) {
      rptr->setWithin(within);
    }
    if (hasExceptEol) {
      rptr->setEolWidth(eolWidth);
      if (hasExceptJogLength) {
        rptr->setLength(length);
        rptr->setEdgeLength(hasEdgeLength);
        rptr->setIncludeLShape(hasIncludeLShape);
      }
    }
    rptr->setExceptSameNet(hasExceptSameNet);
    rptr->setExceptSameMetal(hasExceptSameMetal);
    rptr->setSameXY(hasSameXY);
  } else if (hasConcaveCorner) {
    rptr->setCornerType(frCornerTypeEnum::CONCAVE);
    if (hasMinLength) {
      rptr->setMinLength(minLength);
    }
    rptr->setExceptNotch(hasExceptNotch);
    if (hasExceptNotchLength) {
      rptr->setExceptNotchLength(notchLength);
    }
    rptr->setExceptSameNet(hasExceptSameNet);
    rptr->setExceptSameMetal(hasExceptSameMetal);
    rptr->setSameXY(hasSameXY);
  } else {
    cout << "Error: getLef58CornerSpacing rule is not well defined, please check...\n";
    return 1;
  }

  ((io::Parser*)data)->tech->addUConstraint(uCon);
  tmpLayer->addLef58CornerSpacingConstraint(rptr);

  return 0;
}
