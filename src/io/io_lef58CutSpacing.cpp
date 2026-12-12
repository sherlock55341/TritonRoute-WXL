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

int io::Parser::getLef58CutClass(void *data, frLayer* tmpLayer, const string &sIn) {
  //bool enableOutput = true;
  bool enableOutput = false;
  if (enableOutput) {
    cout <<endl <<"  PROPERTY LEF58_CUTCLASS \"";
  }
  istringstream istr(sIn);
  string word;

  string  name       = "";
  frCoord viaWidth   = 0;
  bool    hViaLength = false;
  frCoord viaLength  = 0;
  bool    hNumCut    = false;
  frUInt4 numCut     = 0;

  while (istr >> word) {
    if (word == string("CUTCLASS")) {
      // initialization
      name       = "";
      viaWidth   = 0;
      hViaLength = false;
      viaLength  = 0;
      hNumCut    = false;
      numCut     = 0;
      if (istr >> name) {
        ;
      } else {
        cout <<"Error: getLef58CutClass" <<endl;
      }
      if (enableOutput) {
        cout <<endl <<"  CUTCLASS " <<name;
      }
    } else if (word == "WIDTH") {
      double tmp;
      if (istr >> tmp) {
        viaWidth = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
      } else {
        cout <<"Error: getLef58CutClass" <<endl;
      }
      if (enableOutput) {
        cout <<" WIDTH " <<tmp;
      }
    } else if (word == "LENGTH") {
      double tmp;
      if (istr >> tmp) {
        hViaLength = true;
        viaLength = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
      } else {
        cout <<"Error: getLef58CutClass" <<endl;
      }
      if (enableOutput) {
        cout <<" LENGTH " <<tmp;
      }
    } else if (word == "CUTS") {
      if (istr >> numCut) {
        hNumCut = true;
      } else {
        cout <<"Error: getLef58CutClass" <<endl;
      }
      if (enableOutput) {
        cout <<" CUTS " <<numCut;
      }
    } else if (word == ";") {
      if (enableOutput) {
        cout <<" ;";
      }
      // push rule here;
      auto cutClass = make_unique<frLef58CutClass>();
      cutClass->setName(name);
      cutClass->setViaWidth(viaWidth);
      if (hViaLength) {
        cutClass->setViaLength(viaLength);
      } else {
        cutClass->setViaLength(viaWidth);
      }
      if (hNumCut) {
        cutClass->setNumCut(numCut);
      } else {
        cutClass->setNumCut(1);
      }
      ((io::Parser*)data)->tech->addCutClass(tmpLayer->getLayerNum(), cutClass);
    }
  }
  if (enableOutput) {
    cout <<"\" ;" <<endl;
  }
  return 0;
}

int io::Parser::getLef58CutSpacing_helper(void *data, frLayer* tmpLayer, const string &sIn) {
  //bool enableOutput = true;
  //bool enableOutput = false;

  string keyword = "";

  istringstream istr(sIn);
  string word;
  stringstream ss;
  while (istr >> word) {
    if (word == string("SPACING")) {
      keyword = "";
      ss.str("");
      ss <<word;
    } else if (keyword == "" && word == string("SAMEMASK")) {
      keyword = "SAMEMASK";
      ss <<" " <<word;
    } else if (word == string("MAXXY")) {
      keyword = "MAXXY";
      ss <<" " <<word;
    } else if (word == string("LAYER")) {
      keyword = "LAYER";
      ss <<" " <<word;
    } else if (word == string("ADJACENTCUTS")) {
      keyword = "ADJACENTCUTS";
      ss <<" " <<word;
    } else if (word == string("PARALLELOVERLAP")) {
      keyword = "PARALLELOVERLAP";
      ss <<" " <<word;
    } else if (word == string("PARALLELWITHIN")) {
      keyword = "PARALLELWITHIN";
      ss <<" " <<word;
    } else if (word == string("SAMEMETALSHAREDEDGE")) {
      keyword = "SAMEMETALSHAREDEDGE";
      ss <<" " <<word;
    } else if (word == string("AREA")) {
      keyword = "AREA";
      ss <<" " <<word;
    } else {
      ss <<" " <<word;
    }
  }

  if (keyword == "LAYER") {
    getLef58CutSpacing_layer(data, tmpLayer, ss.str());
  } else if (keyword == "ADJACENTCUTS") {
    getLef58CutSpacing_adjacentCuts(data, tmpLayer, ss.str());
  } else {
    cout << "Warning: unsupported LEF58_SPACING branch" << keyword << ", skipped...\n"; //skip unsupported rules
    cout << sIn << endl;
  }

  return 0;

}

int io::Parser::getLef58CutSpacing(void *data, frLayer* tmpLayer, const string &sIn) {
  //bool enableOutput = true;
  bool enableOutput = false;
  if (enableOutput) {
    cout <<endl <<"  PROPERTY LEF58_SPACING \"";
  }
  istringstream istr(sIn);
  string word;
  stringstream ss;
  while (istr >> word) {
    if (word == string("SPACING")) {
      ss.str("");
      ss <<word;
    } else if (word == ";") {
      ss <<" " <<word;
      getLef58CutSpacing_helper(data, tmpLayer, ss.str());
    } else {
      ss <<" " <<word;
    }
  }
  if (enableOutput) {
    cout <<"\" ;" <<endl;
  }
  return 0;
}

int io::Parser::getLef58CutSpacing_layer(void *data, frLayer* tmpLayer, const string &sIn) {
  // bool enableOutput = true;
  bool enableOutput = false;
  bool isSkip = false;

  frCoord cutSpacing = -1;
  bool isCenterToCenter = false;
  bool isSameNet = false;
  bool isSameMetal = false;
  bool isSameVia = false;

  string secondLayerName;
  bool isStack = false;
  frCoord orthogonalSpacing = -1;
  string className;
  bool isShortEdgeOnly = false;
  frCoord prl = -1;
  bool isConcaveCorner = false;;
  frCoord width = -1;
  frCoord enclosure = -1;
  frCoord edgeLength = -1;
  frCoord parLength = -1;
  frCoord parWithin = -1;
  frCoord edgeEnclosure = -1;
  frCoord adjEnclosure = -1;
  frCoord extension = -1;
  frCoord eolWidth = -1;
  frCoord minLength = -1;
  bool isMaskOverlap = false;
  bool isWrongDirection = false;

  istringstream istr(sIn);
  string word;

  string keyword = "";

  auto con = make_unique<frLef58CutSpacingConstraint>();

  while (istr >> word) {
    if (word == string("SPACING")) {
      double tmp;
      if (istr >> tmp) {
        cutSpacing = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
        con->setCutSpacing(cutSpacing);
      } else {
        isSkip = true;
      }
      if (enableOutput) {
        cout <<endl <<"  SPACING " <<tmp;
      }
    } else if (word == string("CENTERTOCENTER")) {
      isCenterToCenter = true;
      con->setCenterToCenter(isCenterToCenter);
    } else if (word == string("SAMENET")) {
      isSameNet = true;
      con->setSameNet(isSameNet);
    } else if (word == string("SAMEMETAL")) {
      isSameMetal = true;
      con->setSameMetal(isSameMetal);
    } else if (word == string("SAMEVIA")) {
      isSameVia = true;
      con->setSameVia(isSameVia);
    } else if (word == string("LAYER")) {
      if (istr >> secondLayerName) {
        con->setSecondLayerName(secondLayerName);
      } else {
        isSkip = true;
      }
      if (enableOutput) {
        cout <<" LAYER " <<secondLayerName;
      }
      if (istr >> word) {
        if (word == string("STACK")) {
          isStack = true;
          con->setStack(isStack);
        } else if (word == string("ORTHOGONALSPACING")) {
          double tmp;
          if (istr >> tmp) {
            orthogonalSpacing = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
            con->setOrthogonalSpacing(orthogonalSpacing);
          } else {
            isSkip = true;
          }
        } else if (word == string("CUTCLASS")) {
          if (istr >> className) {
            con->setCutClassName(className);
            auto cutClassIdx = tmpLayer->getCutClassIdx(className);
            if (cutClassIdx != -1) {
              // cout << "cutClassIdx = " << cutClassIdx << endl;
              con->setCutClassIdx(cutClassIdx);
            } else {
              isSkip = true;
            }
          } else {
            isSkip = true;
          }
          if (enableOutput) {
            cout <<" CUTCLASS " <<className;
          }
          // cut class branch
          if (istr >> word) {
            if (word == string("SHORTEDGEONLY")) {
              isShortEdgeOnly = true;
              con->setShortEdgeOnly(isShortEdgeOnly);
              if (istr >> word) {
                if (word == string("PRL")) {
                  double tmp;
                  if (istr >> tmp) {
                    prl = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
                    con->setPrl(prl);
                  } else {
                    isSkip = true;
                  }
                }
              }
            } else if (word == string("CONCAVECORNER")) {
              isConcaveCorner = true;
              con->setConcaveCorner(isConcaveCorner);
              if (enableOutput) {
                cout << " CONCAVECORNER";
              }
              if (istr >> word) {
                if (word == string("WIDTH")) {
                  double tmp;
                  if (istr >> tmp) {
                    width = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
                    con->setWidth(width);
                    if (istr >> word) {
                      if (word == string("ENCLOSURE")) {
                        if (istr >> tmp) {
                          enclosure = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
                          con->setEnclosure(enclosure);
                          if (istr >> word) {
                            if (word == string("EDGELENGTH")) {
                              if (istr >> tmp) {
                                edgeLength = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
                                con->setEdgeLength(edgeLength);
                              } else {
                                isSkip = true;
                              }
                            } else {
                              isSkip = true;
                            }
                          } else {
                            isSkip = true;
                          }
                        } else {
                          isSkip = true;
                        }
                      } else {
                        isSkip = true;
                      }
                    } else {
                      isSkip = true;
                    }
                  } else {
                    isSkip = true;
                  }
                } else if (word == string("PARALLEL")) {
                  double tmp;
                  if (istr >> tmp) {
                    parLength = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
                    con->setParLength(parLength);
                    if (istr >> word) {
                      if (word == string("WITHIN")) {
                        if (istr >> tmp) {
                          parWithin = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
                          con->setParWithin(parWithin);
                          if (istr >> word) {
                            if (word == string("ENCLOSURE")) {
                              if (istr >> tmp) {
                                enclosure = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
                                con->setEnclosure(enclosure);
                              } else {
                                isSkip = true;
                              }
                            } else {
                              isSkip = true;
                            }
                          } else {
                            isSkip = true;
                          }
                        } else {
                          isSkip = true;
                        }
                      } else {
                        isSkip = true;
                      }
                    } else {
                      isSkip = true;
                    }
                  } else {
                    isSkip = true;
                  }
                } else if (word == string("EDGELENGTH")) {
                  double tmp;
                  if (istr >> tmp) {
                    edgeLength = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
                    con->setEdgeLength(edgeLength);
                    if (istr >> word) {
                      if (word == string("ENCLOSURE")) {
                        if (istr >> tmp) {
                          edgeEnclosure = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
                          con->setEdgeEnclosure(edgeEnclosure);
                          if (istr >> tmp) {
                            adjEnclosure = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
                            con->setAdjEnclosure(adjEnclosure);
                          } else {
                            isSkip = true;
                          }
                        } else {
                          isSkip = true;
                        }
                      } else {
                        isSkip = true;
                      }
                    } else {
                      isSkip = true;
                    }
                  } else {
                    isSkip = true;
                  }
                }
              } else {
                isSkip = true;
              }
            } else if (word == string("EXTENSION")) {
              double tmp;
              if (istr >> tmp) {
                extension = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
                con->setExtension(extension);
              } else {
                isSkip = true;
              }
            } else if (word == string("NONEOLCONVEXCORNER")) {
              double tmp;
              if (istr >> tmp) {
                if (enableOutput) {
                  cout << " NONEOLCONVEXCORNER " << tmp;
                }
                eolWidth = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
                con->setEolWidth(eolWidth);
                if (istr >> word) {
                  if (word == string("MINLENGTH")) {
                    if (istr >> tmp) {
                      if (enableOutput) {
                        cout << " MINLENGTH " << tmp;
                      }
                      minLength = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
                      con->setMinLength(minLength);
                    } else {
                      isSkip = true;
                    }
                  } else {
                    ;
                  }
                }
              }
            } else if (word == string("ABOVEWIDTH")) {
              double tmp;
              if (istr >> tmp) {
                width = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
                con->setWidth(width);
                if (istr >> word) {
                  if (word == string("ENCLOSURE")) {
                    if (istr >> tmp) {
                      enclosure = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
                      con->setEnclosure(enclosure);
                    } else {
                      isSkip = true;
                    }
                  } else {
                    isSkip = true;
                  }
                }
              } else {
                isSkip = true;
              }
            } else if (word == string("MASKOVERLAP")) {
              isMaskOverlap = true;
              con->setMaskOverlap(isMaskOverlap);
            } else if (word == string("WRONGDIRECTION")) {
              isWrongDirection = true;
              con->setWrongDirection(isWrongDirection);
            } else {
              isSkip = true;
            }
          }
        }
      }
    }
  }

  if (isSkip) {
    cout << "Error: getLef58CutSpacing_layer" << endl;
    cout << sIn << endl;
  } else {
    // cout << "addLef58CutSpacingConstraint\n";
    tmpLayer->addLef58CutSpacingConstraint(con.get());
    unique_ptr<frConstraint> lef58CutSpacingTempPtr = std::move(con);
    ((io::Parser*)data)->tech->addUConstraint(lef58CutSpacingTempPtr);

  }
  return 0;
}

// lefdef ref spacing
int io::Parser::getLef58CutSpacing_adjacentCuts(void *data, frLayer* tmpLayer, const string &sIn) {
  bool enableOutput = false;
  // bool enableOutput = true;

  bool isSkip = false;

  frCoord  cutSpacing = -1;
  bool isCenterToCenter = false;
  bool isSameNet = false;
  bool isSameMetal = false;
  bool isSameVia = false;
  int numAdjCuts = -1;
  int exactAlignedCut = -1;
  // two cuts
  int twoCuts = -1;
  frCoord twoCutsSpacing = -1;
  bool isSameCut = false;
  // within
  frCoord cutWithin1 = -1;
  frCoord cutWithin2 = -1;

  bool isExceptSamePGNet;
  frCoord exceptAllWithin;
  bool isAbove = false;
  bool isBelow = false;
  frCoord enclosure = -1;
  // cutclass
  string cutClassName = "";
  bool isToAll = false;
  bool isNoPrl = false;
  bool isSideParallelOverlap = false;
  bool isSameMask = false;

  istringstream istr(sIn);
  string word;

  string keyword = "";

  auto con = make_unique<frLef58CutSpacingConstraint>();

  while (istr >> word) {
    if (word == string("SPACING")) {
      double tmp;
      if (istr >> tmp) {
        cutSpacing = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
        con->setCutSpacing(cutSpacing);
      } else {
        isSkip = true;
      }
      if (enableOutput) {
        cout <<endl <<"  SPACING " <<tmp;
      }
    } else if (word == string("CENTERTOCENTER")) {
      isCenterToCenter = true;
      con->setCenterToCenter(isCenterToCenter);
    } else if (word == string("SAMENET")) {
      isSameNet = true;
      con->setSameNet(isSameNet);
    } else if (word == string("SAMEMETAL")) {
      isSameMetal = true;
      con->setSameMetal(isSameMetal);
    } else if (word == string("SAMEVIA")) {
      isSameVia = true;
      con->setSameVia(isSameVia);
    } else if (word == string("ADJACENTCUTS")) {
      if (istr >> numAdjCuts) {
        con->setAdjacentCuts(numAdjCuts);
        if (enableOutput) {
          cout << " ADJACENTCUTS " << numAdjCuts;
        }
      } else {
        isSkip = true;
      }
      while (istr >> word) {
        if (word == string("EXACTALIGNED")) {
          if (istr >> exactAlignedCut) {
            con->setExactAlignedCut(exactAlignedCut);
          } else {
            isSkip = true;
          }
        } else if (word == string("TWOCUTS")) {
          if (istr >> twoCuts) {
            con->setTwoCuts(twoCuts);
            if (enableOutput) {
              cout << " TWOCUTS " << twoCuts;
            }
            streampos pos = istr.tellg();
            bool done = false;
            while (!done) {
              if (istr >> word) {
                if (word == string("TWOCUTSSPACING")) {
                  double tmp;
                  if (istr >> tmp) {
                    twoCutsSpacing = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
                    con->setTwoCutsSpacing(twoCutsSpacing);
                    pos = istr.tellg();
                  } else {
                    isSkip = true;
                  }
                } else if (word == string("SAMECUT")) {
                  isSameCut = true;
                  con->setSameCut(isSameCut);
                  pos = istr.tellg();
                } else {
                  done = true;
                }
              }
            }
            istr.seekg(pos);
          } else {
            isSkip = true;
          }
        } else if (word == string("WITHIN")) {
          streampos pos = istr.tellg();
          double tmp1;
          double tmp2;
          if (istr >> tmp1) {
            pos = istr.tellg();
          } else {
            isSkip = true;
          }
          // TODO: bring this back after figure out how to correctly use seekg / tellg
          // if (istr >> tmp2) {
          //   cutWithin1 = frCoord(round(tmp1 * ((io::Parser*)data)->tech->getDBUPerUU()));
          //   cutWithin2 = frCoord(round(tmp2 * ((io::Parser*)data)->tech->getDBUPerUU()));
          //   con->setCutWithin1(cutWithin1);
          //   con->setCutWithin2(cutWithin2);
          //   pos = istr.tellg();
          // } else {
            cutWithin2 = frCoord(round(tmp1 * ((io::Parser*)data)->tech->getDBUPerUU()));
            con->setCutWithin(cutWithin2);
            // istr.seekg(pos);
            if (enableOutput) {
              cout << " WITHIN " << tmp1;
            }
          // }
        } else if (word == string("EXCEPTSAMEPGNET")) {
          isExceptSamePGNet = true;
          con->setExceptSamePGNet(isExceptSamePGNet);
        } else if (word == string("EXCEPTALLWITHIN")) {
          double tmp;
          if (istr >> tmp) {
            exceptAllWithin = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
            con->setExceptAllWithin(exceptAllWithin);
          } else {
            isSkip = true;
          }
        } else if (word == string("ENCLOSURE")) {
          streampos pos = istr.tellg();
          if (istr >> word) {
            if (word == string("ABOVE")) {
              isAbove = true;
              con->setAbove(isAbove);
            } else if (word == string("BELOW")) {
              isBelow = true;
              con->setBelow(isBelow);
            } else {
              istr.seekg(pos);
            }
          }
          double tmp;
          if (istr >> tmp) {
            enclosure = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
            con->setEnclosure(enclosure);
          } else {
            isSkip = true;
          }
        } else if (word == string("CUTCLASS")) {
          if (istr >> cutClassName) {
            con->setCutClassName(cutClassName);
            auto cutClassIdx = tmpLayer->getCutClassIdx(cutClassName);
            if (cutClassIdx != -1) {
              // cout << "cutClassIdx = " << cutClassIdx << endl;
              con->setCutClassIdx(cutClassIdx);
            } else {
              isSkip = true;
            }
            if (enableOutput) {
              cout << " CUTCLASS " << cutClassName;
            }
          } else {
            isSkip = true;
          }
          streampos pos = istr.tellg();
          string word1, word2;
          if (istr >> word1 && istr >> word2) {
            if (word1 == string("TO") && word2 == string("ALL")) {
              isToAll = true;
              con->setToAll(isToAll);
            } else {
              istr.seekg(pos);
            }
          }
        } else if (word == string("NOPRL")) {
          isNoPrl = true;
          con->setNoPrl(isNoPrl);
        } else if (word == string("SIDEPARALLELOVERLAP")) {
          isSideParallelOverlap = true;
          con->setSideParallelOverlap(isSideParallelOverlap);
        } else if (word == string("SAMEMASK")) {
          isSameMask = true;
          con->setSameMask(isSameMask);
        } else {
          isSkip = true;
        }
      }
    }
  }

  if (enableOutput) {
    cout << endl;
  }

  if (isSkip) {
    cout << "Error: getLef58CutSpacing_adjacentCuts" << endl;
  } else {
    // cout << "addLef58CutSpacingConstraint\n";
    tmpLayer->addLef58CutSpacingConstraint(con.get());
    unique_ptr<frConstraint> lef58CutSpacingTempPtr = std::move(con);
    ((io::Parser*)data)->tech->addUConstraint(lef58CutSpacingTempPtr);
  }
  return 0;
}

// int io::Parser::getLef58CutSpacing_parallelWithin(void *data, frLayer* tmpLayer, const string &sIn) {
//   bool enableOutput = false;
//   //bool enableOutput = true;

//   bool     skip             = false;
//   frCoord  cutSpacing       = 0;
//   frCoord  within           = 0;
//   bool     hasExceptSameNet = false;
//   bool     hasCutClass      = false;
//   frString className        = "";
//   bool     hasLongEdgeOnly  = false;
//   //bool     hasEnc           = false;
//   frCoord  enclosure        = 0;
//   bool     isAbove          = false;
//   //bool     hasParallel      = false;
//   frCoord  parLength        = 0;
//   frCoord  parWithin        = 0;

//   istringstream istr(sIn);
//   string word;

//   string keyword = "";
//   int stage = 0;
//   while (istr >> word) {
//     if (word == string("SPACING")) {
//       double tmp;
//       if (istr >> tmp) {
//         cutSpacing = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
//       } else {
//         cout <<"Error: getLef58CutSpacing_parallelWithin" <<endl;
//       }
//       if (enableOutput) {
//         cout <<endl <<"  SPACING " <<tmp;
//       }
//     } else if (word == string("PARALLELWITHIN")) {
//       double tmp;
//       if (istr >> tmp) {
//         within = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
//       } else {
//         cout <<"Error: getLef58CutSpacing_parallelWithin" <<endl;
//       }
//       if (enableOutput) {
//         cout <<" PARALLELWITHIN " <<tmp;
//       }
//     } else if (word == string("EXCEPTSAMENET")) {
//       hasExceptSameNet = true;
//       if (enableOutput) {
//         cout <<" EXCEPTSAMENET";
//       }
//     } else if (word == string("CUTCLASS")) {
//       hasCutClass = true;
//       if (istr >> className) {
//         ;
//       } else {
//         cout <<"Error: getLef58CutSpacing_parallelWithin" <<endl;
//       }
//       if (enableOutput) {
//         cout <<" CUTCLASS " <<className;
//       }
//     } else if (word == string("LONGEDGEONLY")) {
//       hasLongEdgeOnly = true;
//       if (enableOutput) {
//         cout <<" LONGEDGEONLY";
//       }
//     } else if (word == string("ENCLOSURE")) {
//       //hasEnc = true;
//       double tmp;
//       if (istr >> tmp) {
//         enclosure = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
//       } else {
//         cout <<"Error: getLef58CutSpacing_parallelWithin" <<endl;
//       }
//       if (enableOutput) {
//         cout <<" ENCLOSURE " <<tmp;
//       }
//     } else if (word == string("ABOVE")) {
//       isAbove = true;
//       if (enableOutput) {
//         cout <<" ABOVE";
//       }
//     } else if (word == string("BELOW")) {
//       isAbove = false;
//       if (enableOutput) {
//         cout <<" BELOW";
//       }
//     } else if (word == string("PARALLEL")) {
//       //hasParallel = true;
//       double tmp;
//       if (istr >> tmp) {
//         parLength = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
//       } else {
//         cout <<"Error: getLef58CutSpacing_parallelWithin" <<endl;
//       }
//       if (enableOutput) {
//         cout <<" PARALLEL " <<tmp;
//       }
//       stage = 1;
//     } else if (stage == 1 && word == string("WITHIN")) {
//       double tmp;
//       if (istr >> tmp) {
//         parWithin = frCoord(round(tmp * ((io::Parser*)data)->tech->getDBUPerUU()));
//       } else {
//         cout <<"Error: getLef58CutSpacing_parallelWithin" <<endl;
//       }
//       if (enableOutput) {
//         cout <<" WITHIN " <<tmp;
//       }
//     } else {
//       if (enableOutput) {
//         cout <<" " <<word;
//       }
//     }
//   }

//   if (skip) {
//     ;
//   } else {
//     auto pw = make_shared<frLef58CutSpacingParallelWithinConstraint>();
//     pw->setParallelWithin(within, hasExceptSameNet);
//     if (hasCutClass) {
//       pw->setClassName(className);
//       pw->setLongEdgeOnly(hasLongEdgeOnly);
//       pw->setEnclosure(enclosure, isAbove);
//       pw->setParallel(parLength, parWithin);
//     }

//     auto con = make_shared<frLef58CutSpacingConstraint>();
//     con->setCutSpacing(cutSpacing);
//     con->setParallelWithinConstraint(pw);
//     tmpLayer->lef58CutSpacingConstraints.push_back(con);
//     ((io::Parser*)data)->tech->addConstraint(con);
//   }
//   return 0;
// }
