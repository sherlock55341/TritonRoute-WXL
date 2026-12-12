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

int snetpath(defrCallbackType_e c, defiNet* ppath, defiUserData ud) {
  int         i, j, x, y, z, count, newLayer;
  char*       layerName;
  double      dist, left, right;
  defiPath*   p;
  defiSubnet  *s;
  int         path;
  defiShield* shield;
  defiWire*   wire;
  int         numX, numY, stepX, stepY;

  if (c != defrSNetPartialPathCbkType)
      return 1;
  if (ud != userData) dataError();

  fprintf (fout, "SPECIALNET partial data\n");

  fprintf(fout, "- %s ", ppath->name());

  count = 0;
  // compName & pinName
  for (i = 0; i < ppath->numConnections(); i++) {
      // set the limit of only 5 items print out in one line
      count++;
      if (count >= 5) {
          fprintf(fout, "\n");
          count = 0;
      }
      fprintf (fout, "( %s %s ) ", ppath->instance(i),
               ppath->pin(i));
      if (ppath->pinIsSynthesized(i))
          fprintf(fout, "+ SYNTHESIZED ");
  }

  // specialWiring
  // POLYGON
  if (ppath->numPolygons()) {
     struct defiPoints points;
    for (i = 0; i < ppath->numPolygons(); i++) {
      fprintf(fout, "\n  + POLYGON %s ", ppath->polygonName(i));
      points = ppath->getPolygon(i);
      for (j = 0; j < points.numPoints; j++)
        fprintf(fout, "%d %d ", points.x[j], points.y[j]);
    }
  }
  // RECT
  if (ppath->numRectangles()) {
     for (i = 0; i < ppath->numRectangles(); i++) {
       fprintf(fout, "\n  + RECT %s %d %d %d %d", ppath->rectName(i),
               ppath->xl(i), ppath->yl(i),
               ppath->xh(i), ppath->yh(i));
     }
  }

  // COVER, FIXED, ROUTED or SHIELD
  if (ppath->numWires()) {
     newLayer = 0;
     for (i = 0; i < ppath->numWires(); i++) {
        newLayer = 0;
        wire = ppath->wire(i);
        fprintf(fout, "\n  + %s ", wire->wireType());
        if (strcmp (wire->wireType(), "SHIELD") == 0)
           fprintf(fout, "%s ", wire->wireShieldNetName());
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
                         fprintf(fout, "NEW %s ", p->getLayer());
                     break;
                case DEFIPATH_VIA:
                     fprintf(fout, "%s ", ignoreViaNames ? "XXX" : p->getVia());
                     break;
                case DEFIPATH_VIAROTATION:
                     fprintf(fout, "%s ",
                             orientStr(p->getViaRotation()));
                     break;
                case DEFIPATH_VIADATA:
                     p->getViaData(&numX, &numY, &stepX, &stepY);
                     fprintf(fout, "DO %d BY %d STEP %d %d ", numX, numY,
                             stepX, stepY);
                     break;
                case DEFIPATH_WIDTH:
                     fprintf(fout, "%d ", p->getWidth());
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
                case DEFIPATH_SHAPE:
                     fprintf(fout, "+ SHAPE %s ", p->getShape());
                     break;
                case DEFIPATH_STYLE:
                     fprintf(fout, "+ STYLE %d ", p->getStyle());
                     break;
              }
           }
        }
        fprintf(fout, "\n");
        count = 0;
     }
  }

  if (ppath->hasSubnets()) {
    for (i = 0; i < ppath->numSubnets(); i++) {
      s = ppath->subnet(i);
      if (s->numConnections()) {
          if (s->pinIsMustJoin(0))
              fprintf(fout, "- MUSTJOIN ");
          else
              fprintf(fout, "- %s ", s->name());
          for (j = 0; j < s->numConnections(); j++) {
              fprintf(fout, " ( %s %s )\n", s->instance(j),
                      s->pin(j));
        }
      }

      // regularWiring
      if (s->numWires()) {
         for (i = 0; i < s->numWires(); i++) {
            wire = s->wire(i);
            fprintf(fout, "  + %s ", wire->wireType());
            for (j = 0; j < wire->numPaths(); j++) {
              p = wire->path(j);
              p->print(fout);
            }
         }
      }
    }
  }

  if (ppath->numProps()) {
    for (i = 0; i < ppath->numProps(); i++) {
        if (ppath->propIsString(i))
           fprintf(fout, "  + PROPERTY %s %s ", ppath->propName(i),
                   ppath->propValue(i));
        if (ppath->propIsNumber(i))
           fprintf(fout, "  + PROPERTY %s %g ", ppath->propName(i),
                   ppath->propNumber(i));
        // BX 180910 read LEF issue (no help)
        switch (ppath->propType(i)) {
           case 'R': fprintf(fout, "REAL ");
                     break;
           case 'I': fprintf(fout, "INTEGER ");
                     break;
           case 'S': fprintf(fout, "STRING ");
                     break;
           case 'Q': fprintf(fout, "QUOTESTRING ");
                     break;
           case 'N': fprintf(fout, "NUMBER ");
                     break;
        }
        fprintf(fout, "\n");
    }
  }

  // SHIELD
  count = 0;
  // testing the SHIELD for 5.3, obsolete in 5.4
  if (ppath->numShields()) {
    for (i = 0; i < ppath->numShields(); i++) {
       shield = ppath->shield(i);
       fprintf(fout, "\n  + SHIELD %s ", shield->shieldName());
       newLayer = 0;
       for (j = 0; j < shield->numPaths(); j++) {
          p = shield->path(j);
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
                    fprintf(fout, "%s ", ignoreViaNames ? "XXX" : p->getVia());
                    break;
               case DEFIPATH_VIAROTATION:
                    if (newLayer)
                       fprintf(fout, "%s ",
                               orientStr(p->getViaRotation()));
                    else
                       fprintf(fout, "Str %s ",
                               p->getViaRotationStr());
                    break;
               case DEFIPATH_WIDTH:
                    fprintf(fout, "%d ", p->getWidth());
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
               case DEFIPATH_SHAPE:
                    fprintf(fout, "+ SHAPE %s ", p->getShape());
                    break;
               case DEFIPATH_STYLE:
                    fprintf(fout, "+ STYLE %d ", p->getStyle());
             }
          }
       }
    }
  }

  // layerName width
  if (ppath->hasWidthRules()) {
    for (i = 0; i < ppath->numWidthRules(); i++) {
        ppath->widthRule(i, &layerName, &dist);
        fprintf (fout, "\n  + WIDTH %s %g ", layerName, dist);
    }
  }

  // layerName spacing
  if (ppath->hasSpacingRules()) {
    for (i = 0; i < ppath->numSpacingRules(); i++) {
        ppath->spacingRule(i, &layerName, &dist, &left, &right);
        if (left == right)
            fprintf (fout, "\n  + SPACING %s %g ", layerName, dist);
        else
            fprintf (fout, "\n  + SPACING %s %g RANGE %g %g ",
                     layerName, dist, left, right);
    }
  }

  if (ppath->hasFixedbump())
    fprintf(fout, "\n  + FIXEDBUMP ");
  if (ppath->hasFrequency())
    fprintf(fout, "\n  + FREQUENCY %g ", ppath->frequency());
  if (ppath->hasVoltage())
    fprintf(fout, "\n  + VOLTAGE %g ", ppath->voltage());
  if (ppath->hasWeight())
    fprintf(fout, "\n  + WEIGHT %d ", ppath->weight());
  if (ppath->hasCap())
    fprintf(fout, "\n  + ESTCAP %g ", ppath->cap());
  if (ppath->hasSource())
    fprintf(fout, "\n  + SOURCE %s ", ppath->source());
  if (ppath->hasPattern())
    fprintf(fout, "\n  + PATTERN %s ", ppath->pattern());
  if (ppath->hasOriginal())
    fprintf(fout, "\n  + ORIGINAL %s ", ppath->original());
  if (ppath->hasUse())
    fprintf(fout, "\n  + USE %s ", ppath->use());

  fprintf(fout, "\n");

  return 0;
}


int snetwire(defrCallbackType_e c, defiNet* ppath, defiUserData ud) {
  int         i, j, x, y, z, count = 0, newLayer;
  defiPath*   p;
  int         path;
  defiWire*   wire;
  defiShield* shield;
  int         numX, numY, stepX, stepY;

  if (c != defrSNetWireCbkType)
      return 1;
  if (ud != userData) dataError();

  // LW block
  //fprintf (fout, "SPECIALNET wire data\n");

  fprintf(fout, "- %s ", ppath->name());

  // POLYGON
  if (ppath->numPolygons()) {
  struct defiPoints points;
  for (i = 0; i < ppath->numPolygons(); i++) {
      fprintf(fout, "\n  + POLYGON %s ", ppath->polygonName(i));

      points = ppath->getPolygon(i);

      for (j = 0; j < points.numPoints; j++) {
    fprintf(fout, "%d %d ", points.x[j], points.y[j]);
      }
  }
  // RECT
  }
  if (ppath->numRectangles()) {
  for (i = 0; i < ppath->numRectangles(); i++) {
      fprintf(fout, "\n  + RECT %s %d %d %d %d", ppath->rectName(i),
            ppath->xl(i), ppath->yl(i),
            ppath->xh(i), ppath->yh(i));
  }
  }
  // VIA
  if (ppath->numViaSpecs()) {
  for (i = 0; i < ppath->numViaSpecs(); i++) {
      fprintf(fout, "\n  + VIA %s ", ppath->viaName(i)),
      fprintf(fout, " %s", ppath->viaOrientStr(i));

      defiPoints points = ppath->getViaPts(i);

      for (int j = 0; j < points.numPoints; j++) {
    fprintf(fout, " %d %d", points.x[j], points.y[j]);
      }
  }
  }

  // specialWiring
  if (ppath->numWires()) {
     newLayer = 0;
     for (i = 0; i < ppath->numWires(); i++) {
        newLayer = 0;
        wire = ppath->wire(i);
        fprintf(fout, "\n  + %s ", wire->wireType());
        if (strcmp (wire->wireType(), "SHIELD") == 0)
           fprintf(fout, "%s ", wire->wireShieldNetName());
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
                         fprintf(fout, "NEW %s ", p->getLayer());
                     break;
                case DEFIPATH_VIA:
                     fprintf(fout, "%s ", ignoreViaNames ? "XXX" : p->getVia());
                     break;
                case DEFIPATH_VIAROTATION:
                     fprintf(fout, "%s ",
                             orientStr(p->getViaRotation()));
                     break;
                case DEFIPATH_VIADATA:
                     p->getViaData(&numX, &numY, &stepX, &stepY);
                     fprintf(fout, "DO %d BY %d STEP %d %d ", numX, numY,
                             stepX, stepY);
                     break;
                case DEFIPATH_WIDTH:
                     fprintf(fout, "%d ", p->getWidth());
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
                case DEFIPATH_SHAPE:
                     fprintf(fout, "+ SHAPE %s ", p->getShape());
                     break;
                case DEFIPATH_STYLE:
                     fprintf(fout, "+ STYLE %d ", p->getStyle());
                     break;
              }
           }
        }
        fprintf(fout, "\n");
        count = 0;
     }
  } else if (ppath->numShields()) {
    for (i = 0; i < ppath->numShields(); i++) {
       shield = ppath->shield(i);
       fprintf(fout, "\n  + SHIELD %s ", shield->shieldName());
       newLayer = 0;
       for (j = 0; j < shield->numPaths(); j++) {
          p = shield->path(j);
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
                    fprintf(fout, "%s ", ignoreViaNames ? "XXX" : p->getVia());
                    break;
               case DEFIPATH_VIAROTATION:
                    fprintf(fout, "%s ",
                            orientStr(p->getViaRotation()));
                    break;
               case DEFIPATH_WIDTH:
                    fprintf(fout, "%d ", p->getWidth());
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
               case DEFIPATH_SHAPE:
                    fprintf(fout, "+ SHAPE %s ", p->getShape());
                    break;
               case DEFIPATH_STYLE:
                    fprintf(fout, "+ STYLE %d ", p->getStyle());
                    break;
             }
          }
       }
    }
  }

  fprintf(fout, "\n");

  return 0;
}

int snetf(defrCallbackType_e c, defiNet* net, defiUserData ud) {
  // For net and special net.
  int         i, j, x, y, z, count, newLayer;
  char*       layerName;
  double      dist, left, right;
  defiPath*   p;
  defiSubnet  *s;
  int         path;
  defiShield* shield;
  defiWire*   wire;
  int         numX, numY, stepX, stepY;

  checkType(c);
  if (ud != userData) dataError();
  if (c != defrSNetCbkType)
      fprintf(fout, "BOGUS NET TYPE  ");

// 5/6/2004 - don't need since I have a callback for the name
//  fprintf(fout, "- %s ", net->name());

  count = 0;
  // compName & pinName
  for (i = 0; i < net->numConnections(); i++) {
      // set the limit of only 5 items print out in one line
      count++;
      if (count >= 5) {
          fprintf(fout, "\n");
          count = 0;
      }
      fprintf (fout, "( %s %s ) ", net->instance(i),
               net->pin(i));
      if (net->pinIsSynthesized(i))
          fprintf(fout, "+ SYNTHESIZED ");
  }

  // specialWiring
  if (net->numWires()) {
     newLayer = 0;
     for (i = 0; i < net->numWires(); i++) {
        newLayer = 0;
        wire = net->wire(i);
        fprintf(fout, "\n  + %s ", wire->wireType());
        if (strcmp (wire->wireType(), "SHIELD") == 0)
           fprintf(fout, "%s ", wire->wireShieldNetName());
        for (j = 0; j < wire->numPaths(); j++) {
            p = wire->path(j);
            p->initTraverse();
            if (testDebugPrint) {
                p->print(fout);
            } else {
                while ((path = (int)p->next()) != DEFIPATH_DONE) {
                  count++;
                  // Don't want the line to be too long
                  //if (count >= 5) {
                  //    fprintf(fout, "\n");
                  //    count = 0;
                  //}
                  switch (path) {
                    case DEFIPATH_LAYER:
                         if (newLayer == 0) {
                             fprintf(fout, "%s ", p->getLayer());
                             newLayer = 1;
                         } else
                             // LW mod
                             //fprintf(fout, "NEW %s ", p->getLayer());
                             fprintf(fout, "\n    NEW %s ", p->getLayer());
                         break;
                    case DEFIPATH_VIA:
                         fprintf(fout, "%s ", ignoreViaNames ? "XXX" : p->getVia());
                         break;
                    case DEFIPATH_VIAROTATION:
                         fprintf(fout, "%s ",
                                 orientStr(p->getViaRotation()));
                         break;
                    case DEFIPATH_VIADATA:
                         p->getViaData(&numX, &numY, &stepX, &stepY);
                         fprintf(fout, "DO %d BY %d STEP %d %d ", numX, numY,
                                 stepX, stepY);
                         break;
                    case DEFIPATH_WIDTH:
                         fprintf(fout, "%d ", p->getWidth());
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
                    case DEFIPATH_SHAPE:
                         fprintf(fout, "+ SHAPE %s ", p->getShape());
                         break;
                    case DEFIPATH_STYLE:
                         fprintf(fout, "+ STYLE %d ", p->getStyle());
                         break;
                    }
                }
            }
        }
        //fprintf(fout, "\n");
        count = 0;
     }
  }

  // POLYGON
  if (net->numPolygons()) {
    struct defiPoints points;

    for (i = 0; i < net->numPolygons(); i++) {
      if (curVer >= 5.8 ) {
   if (strcmp(net->polyRouteStatus(i), "") != 0) {
     fprintf(fout, "\n  + %s ", net->polyRouteStatus(i));
     if (strcmp(net->polyRouteStatus(i), "SHIELD") == 0) {
        fprintf(fout, "\n  + %s ", net->polyRouteStatusShieldName(i));
     }
         }
         if (strcmp(net->polyShapeType(i), "") != 0) {
     fprintf(fout, "\n  + SHAPE %s ", net->polyShapeType(i));
         }
      }
      if (net->polyMask(i)) {
    fprintf(fout, "\n  + MASK %d + POLYGON %s ", net->polyMask(i),
      net->polygonName(i));
      } else {
          fprintf(fout, "\n  + POLYGON %s ", net->polygonName(i));
      }
      points = net->getPolygon(i);
      for (j = 0; j < points.numPoints; j++)
        fprintf(fout, "%d %d ", points.x[j], points.y[j]);
    }
  }
  // RECT
  if (net->numRectangles()) {
    for (i = 0; i < net->numRectangles(); i++) {
      if (curVer >= 5.8 ) {
        if (strcmp(net->rectRouteStatus(i), "") != 0) {
          fprintf(fout, "\n  + %s ", net->rectRouteStatus(i));
          if (strcmp(net->rectRouteStatus(i), "SHIELD") == 0) {
            fprintf(fout, "\n  + %s ", net->rectRouteStatusShieldName(i));
          }
        }
        if (strcmp(net->rectShapeType(i), "") != 0) {
          fprintf(fout, "\n  + SHAPE %s ", net->rectShapeType(i));
        }
      }
      if (net->rectMask(i)) {
        fprintf(fout, "\n  + MASK %d + RECT %s %d %d %d %d",
                net->rectMask(i), net->rectName(i), net->xl(i),
                net->yl(i), net->xh(i), net->yh(i));
      } else {
        fprintf(fout, "\n  + RECT %s %d %d %d %d",
                net->rectName(i), net->xl(i),
                net->yl(i),
                net->xh(i),
                net->yh(i));
      }
    }
  }
  // VIA
  if (curVer >= 5.8 && net->numViaSpecs()) {
    for (i = 0; i < net->numViaSpecs(); i++) {
      if (strcmp(net->viaRouteStatus(i), "") != 0) {
        fprintf(fout, "\n  + %s ", net->viaRouteStatus(i));
        if (strcmp(net->viaRouteStatus(i), "SHIELD") == 0) {
          fprintf(fout, "\n  + %s ", net->viaRouteStatusShieldName(i));
        }
      }
      if (strcmp(net->viaShapeType(i), "") != 0) {
        fprintf(fout, "\n  + SHAPE %s ", net->viaShapeType(i));
      }
      if (net->topMaskNum(i) || net->cutMaskNum(i) || net->bottomMaskNum(i)) {
        fprintf(fout, "\n  + MASK %d%d%d + VIA %s ", net->topMaskNum(i),
                net->cutMaskNum(i),
                net->bottomMaskNum(i),
                net->viaName(i));
      } else {
        fprintf(fout, "\n  + VIA %s ", net->viaName(i));
      }
      fprintf(fout, " %s", net->viaOrientStr(i));

      defiPoints points = net->getViaPts(i);

      for (int j = 0; j < points.numPoints; j++) {
        fprintf(fout, " %d %d", points.x[j], points.y[j]);
      }
      fprintf(fout, ";\n");
    }
  }

  if (net->hasSubnets()) {
    for (i = 0; i < net->numSubnets(); i++) {
      s = net->subnet(i);
      if (s->numConnections()) {
          if (s->pinIsMustJoin(0))
              fprintf(fout, "- MUSTJOIN ");
          else
              fprintf(fout, "- %s ", s->name());
          for (j = 0; j < s->numConnections(); j++) {
              fprintf(fout, " ( %s %s )\n", s->instance(j),
                      s->pin(j));
        }
      }

      // regularWiring
      if (s->numWires()) {
         for (i = 0; i < s->numWires(); i++) {
            wire = s->wire(i);
            fprintf(fout, "  + %s ", wire->wireType());
            for (j = 0; j < wire->numPaths(); j++) {
              p = wire->path(j);
              p->print(fout);
            }
         }
      }
    }
  }

  if (net->numProps()) {
    for (i = 0; i < net->numProps(); i++) {
        if (net->propIsString(i))
           fprintf(fout, "  + PROPERTY %s %s ", net->propName(i),
                   net->propValue(i));
        if (net->propIsNumber(i))
           fprintf(fout, "  + PROPERTY %s %g ", net->propName(i),
                   net->propNumber(i));
        // switch (net->propType(i)) {
        //    case 'R': fprintf(fout, "REAL ");
        //              break;
        //    case 'I': fprintf(fout, "INTEGER ");
        //              break;
        //    case 'S': fprintf(fout, "STRING ");
        //              break;
        //    case 'Q': fprintf(fout, "QUOTESTRING ");
        //              break;
        //    case 'N': fprintf(fout, "NUMBER ");
        //              break;
        // }
        fprintf(fout, "\n");
    }
  }

  // SHIELD
  count = 0;
  // testing the SHIELD for 5.3, obsolete in 5.4
  if (net->numShields()) {
    for (i = 0; i < net->numShields(); i++) {
       shield = net->shield(i);
       fprintf(fout, "\n  + SHIELD %s ", shield->shieldName());
       newLayer = 0;
       for (j = 0; j < shield->numPaths(); j++) {
          p = shield->path(j);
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
                    fprintf(fout, "%s ", ignoreViaNames ? "XXX" : p->getVia());
                    break;
               case DEFIPATH_VIAROTATION:
                    fprintf(fout, "%s ",
                            orientStr(p->getViaRotation()));
                    break;
               case DEFIPATH_WIDTH:
                    fprintf(fout, "%d ", p->getWidth());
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
               case DEFIPATH_SHAPE:
                    fprintf(fout, "+ SHAPE %s ", p->getShape());
                    break;
               case DEFIPATH_STYLE:
                    fprintf(fout, "+ STYLE %d ", p->getStyle());
                    break;
             }
          }
       }
    }
  }

  // layerName width
  if (net->hasWidthRules()) {
    for (i = 0; i < net->numWidthRules(); i++) {
        net->widthRule(i, &layerName, &dist);
        fprintf (fout, "\n  + WIDTH %s %g ", layerName, dist);
    }
  }

  // layerName spacing
  if (net->hasSpacingRules()) {
    for (i = 0; i < net->numSpacingRules(); i++) {
        net->spacingRule(i, &layerName, &dist, &left, &right);
        if (left == right)
            fprintf (fout, "\n  + SPACING %s %g ", layerName, dist);
        else
            fprintf (fout, "\n  + SPACING %s %g RANGE %g %g ",
                     layerName, dist, left, right);
    }
  }

  if (net->hasFixedbump())
    fprintf(fout, "\n  + FIXEDBUMP ");
  if (net->hasFrequency())
    fprintf(fout, "\n  + FREQUENCY %g ", net->frequency());
  if (net->hasVoltage())
    fprintf(fout, "\n  + VOLTAGE %g ", net->voltage());
  if (net->hasWeight())
    fprintf(fout, "\n  + WEIGHT %d ", net->weight());
  if (net->hasCap())
    fprintf(fout, "\n  + ESTCAP %g ", net->cap());
  if (net->hasSource())
    fprintf(fout, "\n  + SOURCE %s ", net->source());
  if (net->hasPattern())
    fprintf(fout, "\n  + PATTERN %s ", net->pattern());
  if (net->hasOriginal())
    fprintf(fout, "\n  + ORIGINAL %s ", net->original());
  if (net->hasUse())
    fprintf(fout, "\n  + USE %s ", net->use());

  fprintf (fout, ";\n");
  --numObjs;
  //if (numObjs <= 0)
  //    fprintf(fout, "END SPECIALNETS\n");
  return 0;
}



#pragma GCC diagnostic pop
