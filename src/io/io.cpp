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

void io::Parser::readLefDef(const string& lefPath, const string& defPath) {
  bool enableOutput = false;
  // bool enableOutput = true;

  if (verbosity > 0) {
    cout <<endl <<"reading lef ..." <<endl;
  }

  readLef(lefPath);

  if (verbosity > 0) {
    cout <<endl;
    cout <<"units:       " <<tech->getDBUPerUU()      <<endl;
    cout <<"#layers:     " <<tech->layers.size()      <<endl;
    cout <<"#macros:     " <<design->refBlocks.size() <<endl;
    cout <<"#vias:       " <<tech->vias.size()        <<endl;
    cout <<"#viarulegen: " <<tech->viaRuleGenerates.size() <<endl;
  }
  //exit(1);
  auto numLefVia = tech->vias.size();

  //tech->printAllConstraints();

  if (enableOutput) {
    //design->printAllMacros();
    // printAllLayers();
    //tech->printAllVias();
    //printLayerMaps();
  }

  if (verbosity > 0) {
    cout <<endl <<"reading def ..." <<endl;
  }

  readDef(defPath);

  if (verbosity > 0) {
    cout <<endl;
    frBox dieBox;
    design->getTopBlock()->getBoundaryBBox(dieBox);
    cout <<"design:      " <<design->getTopBlock()->getName()    <<endl;
    cout <<"die area:    " <<dieBox                              <<endl;
    cout <<"trackPts:    " <<design->getTopBlock()->getTrackPatterns().size() <<endl;
    cout <<"defvias:     " <<tech->vias.size() - numLefVia       <<endl;
    cout <<"#components: " <<design->getTopBlock()->insts.size() <<endl;
    cout <<"#terminals:  " <<design->getTopBlock()->terms.size() <<endl;
    cout <<"#snets:      " <<design->getTopBlock()->snets.size() <<endl;
    cout <<"#nets:       " <<design->getTopBlock()->nets.size()  <<endl;
    //cout <<"#pins:       " <<numPins <<endl;
  }
  //cout <<flush;

  if (enableOutput) {
    //tech->printAllVias();
    //design->printAllComps();
    //printCompMaps();
    //design->printAllTerms();
    //printTermMaps();
    //printAllNets();
    //printAllTrackGens();
    //printAllTrackPatterns();
  }
  //exit(1);

}

void io::Parser::readGuide(const string& guidePath) {

  if (verbosity > 0) {
    cout <<endl <<"reading guide ..." <<endl;
  }

  int numGuides = 0;

  string netName = "";
  frNet* net = nullptr;

  ifstream fin(guidePath);
  string line;
  frBox  box;
  frLayerNum layerNum;

  if (fin.is_open()){
    while (fin.good()) {
      getline(fin, line);
      //cout <<line <<endl <<line.size() <<endl;
      if (line == "(" || line == "") continue;
      if (line == ")") {
        continue;
      }

      stringstream ss(line);
      string word = "";
      vector<string> vLine;
      while (!ss.eof()) {
        ss >>word;
        vLine.push_back(word);
        //cout <<word <<" ";
      }
      //cout <<endl;

      if (vLine.size() == 0) {
        cout <<"Error: reading guide file!" <<endl;
        exit(2);
      } else if (vLine.size() == 1) {
        netName = vLine[0];
        if (design->topBlock->name2net.find(vLine[0]) == design->topBlock->name2net.end()) {
          cout <<"Error: cannot find net: " <<vLine[0] <<endl;
          exit(2);
        }
        net = design->topBlock->name2net[netName];
      } else if (vLine.size() == 5) {
        if (tech->name2layer.find(vLine[4]) == tech->name2layer.end()) {
          cout <<"Error: cannot find layer: " <<vLine[4] <<endl;
          exit(2);
        }
        layerNum = tech->name2layer[vLine[4]]->getLayerNum();
        box.set(stoi(vLine[0]), stoi(vLine[1]), stoi(vLine[2]), stoi(vLine[3]));
        frRect rect;
        rect.setBBox(box);
        rect.setLayerNum(layerNum);
        //tmpGuides[netName].push_back(rect);
        tmpGuides[net].push_back(rect);
        ++numGuides;
        if (numGuides < 1000000) {
          if (numGuides % 100000 == 0) {
            cout <<"guideIn read " <<numGuides <<" guides" <<endl;
          }
        } else {
          if (numGuides % 1000000 == 0) {
            cout <<"guideIn read " <<numGuides <<" guides" <<endl;
          }
        }

      } else {
        cout <<"Error: reading guide file!" <<endl;
        exit(2);
      }
    }
    fin.close();
  } else {
    cout <<"Error: failed to open guide file" <<endl;
    exit(2);
  }

  if (verbosity > 0) {
    cout <<endl;
    cout <<"#guides:     " <<numGuides <<endl;
  }

}
