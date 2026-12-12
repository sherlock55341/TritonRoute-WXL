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

#include <stdio.h>
#include <string.h>
// #include <fstream>
#ifndef WIN32
#   include <unistd.h>
#endif /* not WIN32 */
#include "defrReader.hpp"
#include "defwWriterCalls.hpp"
#include "global.h"
#include "frBaseTypes.h"
#include "db/obj/frShape.h"
#include "db/obj/frVia.h"
#include "io/defw_internal.h"

//using namespace std;
using namespace fr;

#include "io/defw_internal.h"

int netpath(defrCallbackType_e, defiNet*, defiUserData) {
  fprintf(fout, "\n");

  fprintf (fout, "Callback of partial path for net\n");

  return 0;
}


int netNamef(defrCallbackType_e c, const char* netName, defiUserData ud) {
  checkType(c);
  if (ud != userData) dataError();
    fprintf(fout, "- %s ", netName);
  return 0;
}

int subnetNamef(defrCallbackType_e c, const char* subnetName, defiUserData ud) {
  checkType(c);
  if (ud != userData) dataError();
    if (curVer >= 5.6)
      fprintf(fout, "   + SUBNET CBK %s ", subnetName);
  return 0;
}

int nondefRulef(defrCallbackType_e c, const char* ruleName, defiUserData ud) {
  checkType(c);
  if (ud != userData) dataError();
    if (curVer >= 5.6)
      fprintf(fout, "   + NONDEFAULTRULE CBK %s ", ruleName);
  return 0;
}

int netf(defrCallbackType_e c, defiNet* net, defiUserData ud) {
  // For net and special net.
  int        i, j, k, w, x, y, z, count, newLayer;
  defiPath*  p;
  defiSubnet *s;
  int        path;
  defiVpin   *vpin;
  // defiShield *noShield;
  defiWire   *wire;

  checkType(c);
  if (ud != userData) dataError();
  if (c != defrNetCbkType)
      fprintf(fout, "BOGUS NET TYPE  ");
  if (net->pinIsMustJoin(0))
      fprintf(fout, "- MUSTJOIN ");
// 5/6/2004 - don't need since I have a callback for the name
//  else
//      fprintf(fout, "- %s ", net->name());

//  net->changeNetName("newNetName");
//  fprintf(fout, "%s ", net->name());
  count = 0;
  // compName & pinName
  for (i = 0; i < net->numConnections(); i++) {
      // set the limit of only 5 items per line
      count++;
      if (count >= 5) {
          fprintf(fout, "\n");
          count = 0;
      }
      fprintf(fout, "( %s %s ) ", net->instance(i),
              net->pin(i));
//      net->changeInstance("newInstance", i);
//      net->changePin("newPin", i);
//      fprintf(fout, "( %s %s ) ", net->instance(i),
//              net->pin(i));
      if (net->pinIsSynthesized(i))
          fprintf(fout, "+ SYNTHESIZED ");
  }

  // fprintf(fout, "abc\n");
  // print routed wire segment
  int cnt = 0;
  fprintf(fout, "\n");

  if (true) {
    if (userData->connFigs.find(net->name()) == userData->connFigs.end()) {
      //std::cout <<"Warning: no routes for " <<net->name() <<std::endl;
    } else {
      for (auto &connFig: userData->connFigs.at(net->name())) {
        if (cnt == 0) {
          fprintf(fout, "  + ROUTED ");
        } else {
          fprintf(fout, "    NEW ");
        }
        if (connFig->typeId() == frcPathSeg) {
          //std::cout <<"here" <<std::endl;
          auto pathSeg = std::dynamic_pointer_cast<frPathSeg>(connFig);
          auto layerName = userData->getTech()->getLayer(pathSeg->getLayerNum())->getName();
          //frCoord defaultWidth = userData->getTech()->getLayer(pathSeg->getLayerNum())->getWidth();
          fprintf(fout, "%s", layerName.c_str());
          frPoint begin, end;
          frSegStyle segStyle;
          pathSeg->getPoints(begin, end);
          // vertical rect
          //if (begin.x() == end.x() && end.y() - begin.y() < defaultWidth) {
          //  fprintf(fout, " ( %d %d ) RECT ( %d %d %d %d )", begin.x(), begin.y(),
          //      -defaultWidth/2, -defaultWidth/2, defaultWidth/2, defaultWidth/2 + end.y() - begin.y());
          //  //std::cout <<"here1" <<std::endl;
          //// horizontal rect
          //} else if (begin.y() == end.y() && end.x() - begin.x() < defaultWidth) {
          //  fprintf(fout, " ( %d %d ) RECT ( %d %d %d %d )", begin.x(), begin.y(),
          //      -defaultWidth/2, -defaultWidth/2, defaultWidth/2 + end.x() - begin.x(), defaultWidth/2);
          //  //std::cout <<"here2" <<std::endl;
          //} else {
            //std::cout <<"here3" <<std::endl;
            pathSeg->getStyle(segStyle);
            if (segStyle.getBeginStyle() == frEndStyle(frcExtendEndStyle)) {
              fprintf(fout, " ( %d %d )", begin.x(), begin.y());
            } else if (segStyle.getBeginStyle() == frEndStyle(frcTruncateEndStyle)) {
              fprintf(fout, " ( %d %d 0 )", begin.x(), begin.y());
            } else if (segStyle.getBeginStyle() == frEndStyle(frcVariableEndStyle)) {
              fprintf(fout, " ( %d %d %d )", begin.x(), begin.y(), segStyle.getBeginExt());
            } else {
              ;
            }
            if (segStyle.getEndStyle() == frEndStyle(frcExtendEndStyle)) {
              fprintf(fout, " ( %d %d )", end.x(), end.y());
            } else if (segStyle.getEndStyle() == frEndStyle(frcTruncateEndStyle)) {
              fprintf(fout, " ( %d %d 0 )", end.x(), end.y());
            } else if (segStyle.getEndStyle() == frEndStyle(frcVariableEndStyle)) {
              fprintf(fout, " ( %d %d %d )", end.x(), end.y(), segStyle.getEndExt());
            } else {
              ;
            }
          //}
          fprintf(fout, "\n");
        } else if (connFig->typeId() == frcVia) {
          auto via = std::dynamic_pointer_cast<frVia>(connFig);
          auto layerName = userData->getTech()->getLayer(via->getViaDef()->getLayer1Num())->getName();
          auto viaName = via->getViaDef()->getName();
          frPoint origin;
          via->getOrigin(origin);
          fprintf(fout, "%s ( %d %d ) %s\n",
                  layerName.c_str(),
                  origin.x(), origin.y(), viaName.c_str());
        } else if (connFig->typeId() == frcPatchWire) {
          auto pwire = std::dynamic_pointer_cast<frPatchWire>(connFig);
          auto layerName = userData->getTech()->getLayer(pwire->getLayerNum())->getName();
          frPoint origin;
          frBox offsetBox;
          pwire->getOrigin(origin);
          pwire->getOffsetBox(offsetBox);
          fprintf(fout, "%s ( %d %d ) RECT ( %d %d %d %d )\n",
                  layerName.c_str(),
                  origin.x(), origin.y(),
                  offsetBox.left(), offsetBox.bottom(), offsetBox.right(), offsetBox.top());
        } else {
          std::cout <<"Error: unknown drt type" <<std::endl;
          return 1;
        }
        cnt++;
      }
    }
  }

  if (net->hasNonDefaultRule())
      fprintf(fout, "+ NONDEFAULTRULE %s\n", net->nonDefaultRule());

  for (i = 0; i < net->numVpins(); i++) {
      vpin = net->vpin(i);
      fprintf(fout, "  + %s", vpin->name());
      if (vpin->layer())
          fprintf(fout, " %s", vpin->layer());
      fprintf(fout, " %d %d %d %d", vpin->xl(), vpin->yl(), vpin->xh(),
              vpin->yh());
      if (vpin->status() != ' ') {
          fprintf(fout, " %c", vpin->status());
          fprintf(fout, " %d %d", vpin->xLoc(), vpin->yLoc());
          if (vpin->orient() != -1)
              fprintf(fout, " %s", orientStr(vpin->orient()));
      }
      fprintf(fout, "\n");
  }

  // regularWiring
  // 180903 BX

  if (false) {
  // if (net->numWires()) {
  // if (curNet->isPreRouted == true && net->numWires() > 0) {
     for (i = 0; i < net->numWires(); i++) {
        newLayer = 0;
        wire = net->wire(i);
        fprintf(fout, "\n  + %s ", wire->wireType());
        count = 0;
        for (j = 0; j < wire->numPaths(); j++) {
           p = wire->path(j);
           p->initTraverse();
           while ((path = (int)p->next()) != DEFIPATH_DONE) {
              count++;
              // Don't want the line to be too long
              if (count >= 5) {
                  fprintf(fout, "\n");
                  count = 0;
              }
              switch (path) {
                case DEFIPATH_LAYER:
                     if (newLayer == 0) {
                         fprintf(fout, "%s ", p->getLayer());
                         newLayer = 1;
                     } else
                         fprintf(fout, "\n    NEW %s ", p->getLayer());
                     break;
              case DEFIPATH_MASK:
                   fprintf(fout, "MASK %d ", p->getMask());
                               break;
                          case DEFIPATH_VIAMASK:
                               fprintf(fout, "MASK %d%d%d ",
                                       p->getViaTopMask(),
                                       p->getViaCutMask(),
                                       p->getViaBottomMask());
                               break;
                          case DEFIPATH_VIA:
                               fprintf(fout, "%s ", ignoreViaNames ? "XXX" : p->getVia());
                               break;
                          case DEFIPATH_VIAROTATION:
                               fprintf(fout, "%s ",
                                       orientStr(p->getViaRotation()));
                               break;
              case DEFIPATH_RECT:
                   p->getViaRect(&w, &x, &y, &z);
                               fprintf(fout, "RECT ( %d %d %d %d ) ", w, x, y, z);
                               break;
              case DEFIPATH_VIRTUALPOINT:
                   p->getVirtualPoint(&x, &y);
                   fprintf(fout, "VIRTUAL ( %d %d ) ", x, y);
                               break;
                          case DEFIPATH_WIDTH:
                               fprintf(fout, "%d ", p->getWidth());
                               break;
                          case DEFIPATH_POINT:
                               p->getPoint(&x, &y);
                               fprintf(fout, "( %d %d ) ", x, y);
                               break;
                          case DEFIPATH_FLUSHPOINT:
                               p->getFlushPoint(&x, &y, &z);
                               fprintf(fout, "( %d %d %d ) ", x, y, z);
                               break;
                          case DEFIPATH_TAPER:
                               fprintf(fout, "TAPER ");
                               break;
                          case DEFIPATH_TAPERRULE:
                               fprintf(fout, "TAPERRULE %s ",p->getTaperRule());
                               break;
                          case DEFIPATH_STYLE:
                               fprintf(fout, "STYLE %d ",p->getStyle());
                               break;
                        }
                     }
        }
        fprintf(fout, "\n");
        count = 0;
     }
  }


  // SHIELDNET
  if (net->numShieldNets()) {
     for (i = 0; i < net->numShieldNets(); i++)
         fprintf(fout, "\n  + SHIELDNET %s", net->shieldNet(i));
  }
  /* obsolete in 5.4
  if (net->numNoShields()) {
     for (i = 0; i < net->numNoShields(); i++) {
         noShield = net->noShield(i);
         fprintf(fout, "\n  + NOSHIELD ");
         newLayer = 0;
         for (j = 0; j < noShield->numPaths(); j++) {
            p = noShield->path(j);
            p->initTraverse();
            while ((path = (int)p->next()) != DEFIPATH_DONE) {
               count++;
               // Don't want the line to be too long
               if (count >= 5) {
                   fprintf(fout, "\n");
                   count = 0;
               }
               switch (path) {
                 case DEFIPATH_LAYER:
                      if (newLayer == 0) {
                          fprintf(fout, "%s ", p->getLayer());
                          newLayer = 1;
                      } else
                          fprintf(fout, "NEW %s ", p->getLayer());
                      break;
                 case DEFIPATH_VIA:
                      fprintf(fout, "%s ", p->getVia());
                      break;
                 case DEFIPATH_VIAROTATION:
                      fprintf(fout, "%s ",
                             orientStr(p->getViaRotation()));
                      break;
                 case DEFIPATH_WIDTH:
                      fprintf(fout, "%d ", p->getWidth());
                      break;
                 case DEFIPATH_POINT:
                      p->getPoint(&x, &y);
                      fprintf(fout, "( %d %d ) ", x, y);
                      break;
                 case DEFIPATH_FLUSHPOINT:
                      p->getFlushPoint(&x, &y, &z);
                      fprintf(fout, "( %d %d %d ) ", x, y, z);
                      break;
                 case DEFIPATH_TAPER:
                      fprintf(fout, "TAPER ");
                      break;
                 case DEFIPATH_TAPERRULE:
                      fprintf(fout, "TAPERRULE %s ",
                              p->getTaperRule());
                      break;
               }
            }
         }
     }
  }
*/

  if (net->hasSubnets()) {
     for (i = 0; i < net->numSubnets(); i++) {
        s = net->subnet(i);
        fprintf(fout, "\n");

        if (s->numConnections()) {
           if (s->pinIsMustJoin(0))
              fprintf(fout, "- MUSTJOIN ");
           else
              fprintf(fout, "  + SUBNET %s ", s->name());
           for (j = 0; j < s->numConnections(); j++)
              fprintf(fout, " ( %s %s )\n", s->instance(j),
                      s->pin(j));

           // regularWiring
           if (s->numWires()) {
              for (k = 0; k < s->numWires(); k++) {
                 newLayer = 0;
                 wire = s->wire(k);
                 fprintf(fout, "  %s ", wire->wireType());
                 count = 0;
                 for (j = 0; j < wire->numPaths(); j++) {
                    p = wire->path(j);
                    p->initTraverse();
                    while ((path = (int)p->next()) != DEFIPATH_DONE) {
                       count++;
                       // Don't want the line to be too long
                       if (count >= 5) {
                           fprintf(fout, "\n");
                           count = 0;
                       }
                       switch (path) {
                         case DEFIPATH_LAYER:
                              if (newLayer == 0) {
                                  fprintf(fout, "%s ", p->getLayer());
                                  newLayer = 1;
                              } else
                                  fprintf(fout, "NEW %s ",
                                          p->getLayer());
                              break;
                         case DEFIPATH_VIA:
                              fprintf(fout, "%s ", ignoreViaNames ? "XXX" : p->getVia());
                              break;
                         case DEFIPATH_VIAROTATION:
                              fprintf(fout, "%s ",
                                      p->getViaRotationStr());
                              break;
                         case DEFIPATH_WIDTH:
                              fprintf(fout, "%d ", p->getWidth());
                              break;
                         case DEFIPATH_POINT:
                              p->getPoint(&x, &y);
                              fprintf(fout, "( %d %d ) ", x, y);
                              break;
                         case DEFIPATH_FLUSHPOINT:
                              p->getFlushPoint(&x, &y, &z);
                              fprintf(fout, "( %d %d %d ) ", x, y, z);
                              break;
                         case DEFIPATH_TAPER:
                              fprintf(fout, "TAPER ");
                              break;
                         case DEFIPATH_TAPERRULE:
                              fprintf(fout, "TAPERRULE  %s ",
                                      p->getTaperRule());
                              break;
                         case DEFIPATH_STYLE:
                              fprintf(fout, "STYLE  %d ",
                                      p->getStyle());
                              break;
                       }
                    }
                 }
              }
           }
         }
      }
   }

  if (net->numProps()) {
    for (i = 0; i < net->numProps(); i++) {
        fprintf(fout, "  + PROPERTY %s ", net->propName(i));
        switch (net->propType(i)) {
           // case 'R': fprintf(fout, "%g REAL ", net->propNumber(i));
                     // break;
           case 'R': fprintf(fout, "%g ", net->propNumber(i));
                     break;
           case 'I': fprintf(fout, "%g INTEGER ", net->propNumber(i));
                     break;
           case 'S': fprintf(fout, "%s STRING ", net->propValue(i));
                     break;
           case 'Q': fprintf(fout, "%s QUOTESTRING ", net->propValue(i));
                     break;
           case 'N': fprintf(fout, "%g NUMBER ", net->propNumber(i));
                     break;
        }
        fprintf(fout, "\n");
    }
  }

  if (net->hasWeight())
    fprintf(fout, "+ WEIGHT %d ", net->weight());
  if (net->hasCap())
    fprintf(fout, "+ ESTCAP %g ", net->cap());
  if (net->hasSource())
    fprintf(fout, "+ SOURCE %s ", net->source());
  if (net->hasFixedbump())
    fprintf(fout, "+ FIXEDBUMP ");
  if (net->hasFrequency())
    fprintf(fout, "+ FREQUENCY %g ", net->frequency());
  if (net->hasPattern())
    fprintf(fout, "+ PATTERN %s ", net->pattern());
  if (net->hasOriginal())
    fprintf(fout, "+ ORIGINAL %s ", net->original());
  if (net->hasUse())
    fprintf(fout, "+ USE %s ", net->use());

  fprintf (fout, ";\n");
  --numObjs;
  //if (numObjs <= 0)
  //    fprintf(fout, "END NETS\n");
  return 0;
}



#pragma GCC diagnostic pop
