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

int io::Parser::getLef58SpacingTable_parallelRunLength(void *data, frLayer* tmpLayer, const string &sIn) {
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

  //if (enableOutput) {
  //  cout <<endl;
  //}

  //cout <<"tblVals " <<endl;
  //for (auto &v1: tblVals) {
  //  for (auto &v2: v1) {
  //    cout <<" " <<v2;
  //  }
  //  cout <<endl;
  //}
  //cout <<"ewVals " <<endl;
  //for (auto &it: ewVals) {
  //  cout <<"idx = " <<it.first <<", " <<"l/h = " <<it.second.first <<"/" <<it.second.second <<endl;
  //}

  //cout <<sIn <<endl;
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
        getLef58SpacingTable_parallelRunLength(data, tmpLayer, ss.str());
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

int io::Parser::getLef58Spacing_endOfLineWithin(void *data, frLayer* tmpLayer, const string &sIn) {
  //bool enableOutput = true;
  bool enableOutput = false;
  //cout <<endl <<"xxx " <<sIn <<endl;
  //if (enableOutput) {
  //  cout <<endl <<"  SPACING";
  //}
  //cout <<"test: " <<sIn <<endl;
  // minspacing
  frCoord eolSpace           = 0;
  frCoord eolWidth           = 0;

  bool    hasExactWidth      = false;

  bool    hasWrongDirSpacing = false;
  frCoord wrongDirSpace      = 0;

  bool    hasOppositeWidth   = false;
  frCoord oppositeWidth      = 0;

  frCoord eolWithin          = 0;

  bool    hasWrongDirWithin  = false;
  frCoord wrongDirWithin     = 0;

  bool    hasSameMask        = false;

  // ENDTOEND
  bool    hasEndToEnd          = false;
  frCoord endToEndSpace        = 0;
  bool    hasCutSpace          = false;
  frCoord oneCutSpace          = 0;
  frCoord twoCutSpace          = 0;
  bool    hasExtension         = false;
  frCoord extension            = 0;
  bool    hasWrongDirExtension = false;
  frCoord wrongDirExtension    = 0;
  bool    hasOtherEndWidth     = false;
  frCoord otherEndWidth        = 0;

  // MINLENGTH/MAXLENGTH
  bool    hasLength          = false;
  bool    isMax              = false;
  frCoord length             = 0;
  bool    hasTwoSides        = false;

  // PARALLELEDGE
  bool    hasParallelEdge          = false;
  bool    hasSubtractEolWidth      = false;
  frCoord parSpace                 = 0;
  frCoord parWithin                = 0;
  bool    hasPrl                   = false;
  frCoord prl                      = 0;
  bool    hasParallelEdgeMinLength = false;
  frCoord parallelEdgeMinLength    = 0;
  bool    hasTwoEdges              = false;
  bool    hasSameMetal             = false;
  bool    hasNonEolCornerOnly      = false;
  bool    hasParallelSameMask      = false;

  bool    skip = false;
  //string stage = "";

  istringstream istr(sIn);
  string word;
  int stage = 0;
  while (istr >> word) {
    if (word == string("SPACING")) {
      double tmp;
      if (istr >> tmp) {
        eolSpace = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
        if (enableOutput) {
          cout <<endl <<"  SPACING " <<tmp;
        }
      } else {
        cout <<"Error: getLef58Spacing_eolSpace" <<endl;
      }
      stage = 0;
    } else if (word == string("ENDOFLINE")) {
      double tmp;
      if (istr >> tmp) {
        eolWidth = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
        if (enableOutput) {
          cout <<" ENDOFLINE " <<tmp;
        }
      } else {
        cout <<"Error: getLef58Spacing_eolSpace" <<endl;
      }
      stage = 0;
    } else if (word == string("EXACTWIDTH")) {
      hasExactWidth = true;
      if (enableOutput) {
        cout <<" EXACTWIDTH";
      }
      stage = 0;
    } else if (word == string("WRONGDIRSPACING")) {
      hasWrongDirSpacing = true;
      double tmp;
      if (istr >> tmp) {
        wrongDirSpace = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
        if (enableOutput) {
          cout <<" WRONGDIRSPACING " <<tmp;
        }
      } else {
        cout <<"Error: getLef58Spacing_eolSpace" <<endl;
      }
      stage = 0;
    } else if (word == string("OPPOSITEWIDTH")) {
      hasOppositeWidth = true;
      double tmp;
      if (istr >> tmp) {
        oppositeWidth = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
        if (enableOutput) {
          cout <<" OPPOSITEWIDTH " <<tmp;
        }
      } else {
        cout <<"Error: getLef58Spacing_eolSpace" <<endl;
      }
      stage = 0;
    } else if (word == string("WITHIN")) {
      double tmp;
      if (istr >> tmp) {
        eolWithin = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
        if (enableOutput) {
          cout <<" WITHIN " <<tmp;
        }
      } else {
        cout <<"Error: getLef58Spacing_eolSpace" <<endl;
      }
      stage = 1;
    } else if (word == string("SAMEMASK")) {
      hasSameMask = true;
      if (enableOutput) {
        cout <<" SAMEMASK";
      }
      stage = 0;
    } else if (word == string("EXCEPTEXACTWIDTH")) {
      if (enableOutput) {
        cout <<" EXCEPTEXACTWIDTH(SKIP)";
      }
      stage = 0;
      skip = true;
    } else if (word == string("FILLCONCAVECORNER")) {
      if (enableOutput) {
        cout <<" FILLCONCAVECORNER(SKIP)";
      }
      stage = 0;
      skip = true;
    } else if (word == string("WITHCUT")) {
      if (enableOutput) {
        cout <<" WITHCUT(SKIP)";
      }
      stage = 0;
    } else if (word == string("ENDPRLSPACING")) {
      if (enableOutput) {
        cout <<" ENDPRLSPACING(SKIP)";
      }
      stage = 0;
      skip = true;
    } else if (word == string("ENDTOEND")) {
      hasEndToEnd = true;
      double tmp;
      if (istr >> tmp) {
        endToEndSpace = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
        if (enableOutput) {
          cout <<" ENDTOEND " <<tmp;
        }
      } else {
        cout <<"Error: getLef58Spacing_eolSpace" <<endl;
      }
      stage = 2;
    } else if (word == string("MAXLENGTH")) {
      hasLength = true;
      isMax     = true;
      double tmp;
      if (istr >> tmp) {
        length = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
        if (enableOutput) {
          cout <<" MAXLENGTH " <<tmp;
        }
      } else {
        cout <<"Error: getLef58Spacing_eolSpace" <<endl;
      }
      stage = 0;
    } else if (stage != 3 && word == string("MINLENGTH")) {
      hasLength = true;
      isMax     = false;
      double tmp;
      if (istr >> tmp) {
        length = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
        if (enableOutput) {
          cout <<" MINLENGTH " <<tmp;
        }
      } else {
        cout <<"Error: getLef58Spacing_eolSpace" <<endl;
      }
      stage = 0;
    } else if (word == string("TWOSIDES")) {
      hasTwoSides = true;
      if (enableOutput) {
        cout <<" TWOSIDES";
      }
      stage = 0;
    } else if (word == string("EQUALRECTWIDTH")) {
      if (enableOutput) {
        cout <<" EQUALRECTWIDTH(SKIP)";
      }
      stage = 0;
      skip = true;
    } else if (word == string("PARALLELEDGE")) {
      hasParallelEdge = true;
      string tmp;
      // read to parSpace
      if (istr >> tmp) {
        if (tmp == string("SUBTRACTEOLWIDTH")) {
          hasSubtractEolWidth = true;
          double tmp2;
          if (istr >> tmp2) {
            parSpace = frCoord(round(tmp2 * ((io::Parser*)data)->tech->getDBUPerUU()));
            if (enableOutput) {
              cout <<" PARALLELEDGE SUBTRACTEOLWIDTH " <<tmp2;
            }
          } else {
            cout <<"Error: getLef58Spacing_eolSpace" <<endl;
          }
        } else {
          parSpace = frCoord(round(stod(tmp) * ((io::Parser*)data)->tech->getDBUPerUU()));
          if (enableOutput) {
            cout <<" PARALLELEDGE " <<tmp;
          }
        }
      } else {
        cout <<"Error: getLef58Spacing_eolSpace" <<endl;
      }
      // read to parWithin
      if (istr >> tmp) {
        if (tmp == string("WITHIN")) {
          double tmp2;
          if (istr >> tmp2) {
            parWithin = frCoord(round(tmp2 * ((io::Parser*)data)->tech->getDBUPerUU()));
            if (enableOutput) {
              cout <<" (PE)WITHIN " <<tmp2;
            }
          } else {
            cout <<"Error: getLef58Spacing_eolSpace" <<endl;
          }
        } else {
          cout <<"Error: getLef58Spacing_eolSpace" <<endl;
        }
      }
      stage = 3;
    } else if (word == string("ENCLOSECUT")) {
      if (enableOutput) {
        cout <<" ENCLOSECUT(SKIP)";
      }
      stage = 0;
      skip = true;
    } else if (word == string(";")) {
      if (enableOutput) {
        cout <<" ;";
      }
      stage = 0;
    } else {
      // stage = 1, read wrongDirWithin
      if (stage == 1) {
        hasWrongDirWithin = true;
        cout <<flush;
        wrongDirWithin = frCoord(round(stod(word) * ((io::Parser*)data)->tech->getDBUPerUU()));
        if (enableOutput) {
          cout <<" " <<word;
        }
        stage = 0;
      // stage = 2, read end to end from onecutspace
      } else if (stage == 2) {
        auto tmp = word;
        if (tmp == string("EXTENSION")) {
          hasExtension = true;
          double tmp2;
          if (istr >> tmp2) {
            extension = frCoord(round(tmp2 * ((io::Parser*)data)->tech->getDBUPerUU()));
            if (enableOutput) {
              cout <<" EXTENSION " <<tmp2;
            }
          } else {
            cout <<"Error: getLef58Spacing_eolSpace" <<endl;
          }
          stage = 20;
        } else if (tmp == string("OTHERENDWIDTH")) {
          hasOtherEndWidth = true;
          double tmp2;
          if (istr >> tmp2) {
            otherEndWidth = frCoord(round(tmp2 * ((io::Parser*)data)->tech->getDBUPerUU()));
            if (enableOutput) {
              cout <<" OTHERENDWIDTH " <<tmp2;
            }
          } else {
            cout <<"Error: getLef58Spacing_eolSpace" <<endl;
          }
        } else {
          hasCutSpace = true;
          oneCutSpace = frCoord(round(stod(tmp) * ((io::Parser*)data)->tech->getDBUPerUU()));
          if (enableOutput) {
            cout <<" " <<tmp;
          }
          double tmp2;
          if (istr >> tmp2) {
            twoCutSpace = frCoord(round(tmp2 * ((io::Parser*)data)->tech->getDBUPerUU()));
            if (enableOutput) {
              cout <<" " <<tmp2;
            }
          } else {
            cout <<"Error: getLef58Spacing_eolSpace" <<endl;
          }
        }
      // stage = 20, read end to end wrongDirExtension
      } else if (stage == 20) {
        hasWrongDirExtension = true;
        wrongDirExtension = frCoord(round(stod(word) * ((io::Parser*)data)->tech->getDBUPerUU()));
        if (enableOutput) {
          cout <<" " <<word;
        }
        stage = 2;
      // stage = 3, read paralleledge from prl
      } else if (stage == 3) {
        if (word == string("PRL")) {
          hasPrl = true;
          double tmp2;
          if (istr >> tmp2) {
            prl = frCoord(round(tmp2 * ((io::Parser*)data)->tech->getDBUPerUU()));
            if (enableOutput) {
              cout <<" PRL " <<tmp2;
            }
          } else {
            cout <<"Error: getLef58Spacing_eolSpace" <<endl;
          }
        } else if (word == string("MINLENGTH")) {
          hasParallelEdgeMinLength = true;
          double tmp2;
          if (istr >> tmp2) {
            parallelEdgeMinLength = frCoord(round(tmp2 * ((io::Parser*)data)->tech->getDBUPerUU()));
            if (enableOutput) {
              cout <<" (PE)MINLENGTH " <<tmp2;
            }
          } else {
            cout <<"Error: getLef58Spacing_eolSpace" <<endl;
          }
        } else if (word == string("TWOEDGES")) {
          hasTwoEdges = true;
        } else if (word == string("SAMEMETAL")) {
          hasSameMetal = true;
        } else if (word == string("NONEOLCORNERONLY")) {
          hasNonEolCornerOnly = true;
        } else if (word == string("PARALLELSAMEMASK")) {
          hasParallelSameMask = true;
        } else {
          ;
        }
      } else {
        ;
      }
    }
  }

  if (skip) {
    ;
  } else {
    auto con = make_shared<frLef58SpacingEndOfLineConstraint>();
    con->setEol(eolSpace, eolWidth, hasExactWidth);
    if (hasWrongDirSpacing) {
      con->setWrongDirSpace(wrongDirSpace);
    }

    auto within = make_shared<frLef58SpacingEndOfLineWithinConstraint>();
    con->setWithinConstraint(within);
    if (hasOppositeWidth) {
      within->setOppositeWidth(oppositeWidth);
    }
    within->setEolWithin(eolWithin);
    if (hasWrongDirWithin) {
      within->setWrongDirWithin(wrongDirWithin);
    }
    if (hasSameMask) {
      within->setSameMask(hasSameMask);
    }
    if (hasEndToEnd) {
      auto endToEnd = make_shared<frLef58SpacingEndOfLineWithinEndToEndConstraint>();
      within->setEndToEndConstraint(endToEnd);
      endToEnd->setEndToEndSpace(endToEndSpace);
      if (hasCutSpace) {
        endToEnd->setCutSpace(oneCutSpace, twoCutSpace);
      }
      if (hasExtension) {
        if (hasWrongDirExtension) {
          endToEnd->setExtension(extension, wrongDirExtension);
        } else {
          endToEnd->setExtension(extension);
        }
      }
      if (hasOtherEndWidth) {
        endToEnd->setOtherEndWidth(otherEndWidth);
      }
    }
    if (hasParallelEdge) {
      auto parallelEdge = make_shared<frLef58SpacingEndOfLineWithinParallelEdgeConstraint>();
      within->setParallelEdgeConstraint(parallelEdge);
      if (hasSubtractEolWidth) {
        parallelEdge->setSubtractEolWidth(hasSubtractEolWidth);
      }
      parallelEdge->setPar(parSpace, parWithin);
      if (hasPrl) {
        parallelEdge->setPrl(prl);
      }
      if (hasParallelEdgeMinLength) {
        parallelEdge->setMinLength(parallelEdgeMinLength);
      }
      if (hasTwoEdges) {
        parallelEdge->setTwoEdges(hasTwoEdges);
      }
      if (hasSameMetal) {
        parallelEdge->setSameMetal(hasSameMetal);
      }
      if (hasNonEolCornerOnly) {
        parallelEdge->setNonEolCornerOnly(hasNonEolCornerOnly);
      }
      if (hasParallelSameMask) {
        parallelEdge->setParallelSameMask(hasParallelSameMask);
      }
    }
    if (hasLength) {
      auto len = make_shared<frLef58SpacingEndOfLineWithinMaxMinLengthConstraint>();
      within->setMaxMinLengthConstraint(len);
      len->setLength(isMax, length, hasTwoSides);
    }

    ((io::Parser*)data)->tech->addConstraint(con);
    //tmpLayer->addConstraint(con);
    tmpLayer->lef58SpacingEndOfLineConstraints.push_back(con);
  }

  //if (enableOutput) {
  //  cout <<endl;
  //}

  return 0;
}

int io::Parser::getLef58Spacing(void *data, frLayer* tmpLayer, const string &sIn) {
  //bool enableOutput = true;
  bool enableOutput = false;
  if (enableOutput) {
    cout <<endl <<"  PROPERTY LEF58_SPACING \"";
  }
  //cout <<sIn <<endl;
  istringstream istr(sIn);
  string word;
  stringstream ss;

  string keyword;
  string keyword2;
  while (istr >> word) {
    if (word == string("SPACING")) {
      ss.str("");
      //ss.str(string("SPACING"));
      //ss.clear();
      //ss.str("");
      ss <<word;
      //cout <<"xxx " <<ss.str() <<endl;
      keyword = "";
    } else if (word == string("EOLPERPENDICULAR")) {
      keyword = "EOLPERPENDICULAR";
      ss <<" " <<word;
    } else if (word == string("AREA")) {
      keyword = "AREA";
      ss <<" " <<word;
    } else if (word == string("LAYER")) {
      keyword = "LAYER";
      ss <<" " <<word;
    } else if (word == string("NOTCHLENGTH")) {
      keyword = "NOTCHLENGTH";
      ss <<" " <<word;
    } else if (word == string("NOTCHSPAN")) {
      keyword = "NOTCHSPAN";
      ss <<" " <<word;
    } else if (word == string("ENDOFLINE")) {
      keyword = "ENDOFLINE";
      ss <<" " <<word;
    } else if (word == string("CONVEXCORNERS")) {
      keyword = "CONVEXCORNERS";
      ss <<" " <<word;
    } else if (word == string("TOCONCAVECORNER")) {
      keyword2 = "TOCONCAVECORNER";
      ss <<" " <<word;
    } else if (word == string("TONOTCHLENGTH")) {
      keyword2 = "TONOTCHLENGTH";
      ss <<" " <<word;
    } else if (word == string(";")) {
      ss <<" " <<word;
      if (keyword == string("ENDOFLINE")) {
        if (keyword2 == string("")) {
          getLef58Spacing_endOfLineWithin(data, tmpLayer, ss.str());
        } else if (keyword2 == string("TOCONCAVECORNER")) {
          ;
        } else if (keyword2 == string("TONOTCHLENGTH")) {
          ;
        } else {
          ;
        }
      } else {
        ; // has keyword, or SAMEMASK, or WRONGDIRECTION, or nothing
      }
    } else {
      ss <<" " <<word;
    }
  }
  if (enableOutput) {
    cout <<"\" ;" <<endl;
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
