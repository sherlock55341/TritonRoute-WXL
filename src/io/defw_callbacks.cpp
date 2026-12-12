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

//using namespace std;
using namespace fr;

#include "io/defw_internal.h"

namespace {
void printSitePlacement(const char* keyword, const defiSite* site) {
  fprintf(fout, "%s %s %g %g %s ", keyword, site->name(),
          site->x_orig(), site->y_orig(), orientStr(site->orient()));
  fprintf(fout, "DO %g BY %g STEP %g %g ;\n", site->x_num(),
          site->y_num(), site->x_step(), site->y_step());
}

void printTimingDisable(const defiTimingDisable* timingDisable) {
  if (timingDisable->hasFromTo())
    fprintf(fout, "- FROMPIN %s %s TOPIN %s %s ",
            timingDisable->fromInst(), timingDisable->fromPin(),
            timingDisable->toInst(), timingDisable->toPin());
  if (timingDisable->hasThru())
    fprintf(fout, "- THRUPIN %s %s ",
            timingDisable->thruInst(), timingDisable->thruPin());
  if (timingDisable->hasMacroFromTo())
    fprintf(fout, "- MACRO %s FROMPIN %s TOPIN %s ",
            timingDisable->macroName(), timingDisable->fromPin(),
            timingDisable->toPin());
  if (timingDisable->hasMacroThru())
    fprintf(fout, "- MACRO %s THRUPIN %s ",
            timingDisable->macroName(), timingDisable->thruPin());
  fprintf(fout, ";\n");
}
}  // namespace

int cls(defrCallbackType_e c, void* cl, defiUserData ud) {
  defiSite* site;  // Site and Canplace and CannotOccupy
  defiBox* box;  // DieArea and
  defiPinCap* pc;
  defiPin* pin;
  int i, j, k;
  defiRow* row;
  defiTrack* track;
  defiGcellGrid* gcg;
  defiVia* via;
  defiRegion* re;
  defiGroup* group;
  defiScanchain* sc;
  defiIOTiming* iot;
  defiFPC* fpc;
  defiTimingDisable* td;
  defiPartition* part;
  defiPinProp* pprop;
  defiBlockage* block;
  defiSlot* slots;
  defiFill* fills;
  defiStyles* styles;
  int xl, yl, xh, yh;
  char *name, *a1, *b1;
  char **inst, **inPin, **outPin;
  int  *bits;
  int  size;
  int corner, typ;
  const char *itemT;
  char dir;
  defiPinAntennaModel* aModel;
  struct defiPoints points;

  checkType(c);
  if (ud != userData) dataError();
  switch (c) {

  case defrSiteCbkType :
         site = (defiSite*)cl;
         printSitePlacement("SITE", site);
         break;
  case defrCanplaceCbkType :
         site = (defiSite*)cl;
         printSitePlacement("CANPLACE", site);
         break;
  case defrCannotOccupyCbkType :
         site = (defiSite*)cl;
         printSitePlacement("CANNOTOCCUPY", site);
         break;
  case defrDieAreaCbkType :
         box = (defiBox*)cl;
         fprintf(fout, "DIEAREA ( %d %d ) ( %d %d ) ;\n\n",
                 box->xl(), box->yl(), box->xh(),
                 box->yh());
         /*
         fprintf(fout, "DIEAREA ");
         points = box->getPoint();
         for (i = 0; i < points.numPoints; i++)
           fprintf(fout, "%d %d ", points.x[i], points.y[i]);
         fprintf(fout, ";\n");*/
         break;
  case defrPinCapCbkType :
         pc = (defiPinCap*)cl;
         if (testDebugPrint) {
             pc->print(fout);
         } else {
             fprintf(fout, "MINPINS %d WIRECAP %g ;\n",
                     pc->pin(), pc->cap());
             --numObjs;
             if (numObjs <= 0)
                 fprintf(fout, "END DEFAULTCAP\n");
         }
         break;
  case defrPinCbkType :
         pin = (defiPin*)cl;
         if (testDebugPrint) {
             pin->print(fout);
         } else {
             fprintf(fout, "- %s + NET %s ", pin->pinName(),
                     pin->netName());
    //         pin->changePinName("pinName");
    //         fprintf(fout, "%s ", pin->pinName());
             if (pin->hasDirection())
                 fprintf(fout, "+ DIRECTION %s ", pin->direction());
             if (pin->hasUse())
                 fprintf(fout, "+ USE %s ", pin->use());
             if (pin->hasNetExpr())
                 fprintf(fout, "+ NETEXPR \"%s\" ", pin->netExpr());
             if (pin->hasSupplySensitivity())
                 fprintf(fout, "+ SUPPLYSENSITIVITY %s ",
                         pin->supplySensitivity());
             if (pin->hasGroundSensitivity())
                 fprintf(fout, "+ GROUNDSENSITIVITY %s ",
                         pin->groundSensitivity());
             if (pin->hasLayer()) {
                 struct defiPoints points;
                 for (i = 0; i < pin->numLayer(); i++) {
                    fprintf(fout, "\n  + LAYER %s ", pin->layer(i));
                    if (pin->layerMask(i))
                        fprintf(fout, "MASK %d ",
                        pin->layerMask(i));
                    if (pin->hasLayerSpacing(i))
                      fprintf(fout, "SPACING %d ",
                             pin->layerSpacing(i));
                    if (pin->hasLayerDesignRuleWidth(i))
                      fprintf(fout, "DESIGNRULEWIDTH %d ",
                             pin->layerDesignRuleWidth(i));
                    pin->bounds(i, &xl, &yl, &xh, &yh);
                    fprintf(fout, "( %d %d ) ( %d %d )", xl, yl, xh, yh);
                 }
                 for (i = 0; i < pin->numPolygons(); i++) {
                    fprintf(fout, "\n  + POLYGON %s ",
                            pin->polygonName(i));
                    if (pin->polygonMask(i))
                      fprintf(fout, "MASK %d ",
                              pin->polygonMask(i));
                    if (pin->hasPolygonSpacing(i))
                      fprintf(fout, "SPACING %d ",
                             pin->polygonSpacing(i));
                    if (pin->hasPolygonDesignRuleWidth(i))
                      fprintf(fout, "DESIGNRULEWIDTH %d ",
                             pin->polygonDesignRuleWidth(i));
                    points = pin->getPolygon(i);
                    for (j = 0; j < points.numPoints; j++)
                      fprintf(fout, "%d %d ", points.x[j], points.y[j]);
                 }
                 for (i = 0; i < pin->numVias(); i++) {
                     if (pin->viaTopMask(i) || pin->viaCutMask(i) || pin->viaBottomMask(i)) {
                         fprintf(fout, "\n  + VIA %s MASK %d%d%d %d %d ",
                             pin->viaName(i),
                             pin->viaTopMask(i),
                             pin->viaCutMask(i),
                             pin->viaBottomMask(i),
                             pin->viaPtX(i),
                             pin->viaPtY(i));
                     } else {
                         fprintf(fout, "\n  + VIA %s %d %d ", pin->viaName(i),
                                 pin->viaPtX(i), pin->viaPtY(i));
                     }
                 }
             }
             if (pin->hasPort()) {
                 struct defiPoints points;
                 defiPinPort* port;
                 for (j = 0; j < pin->numPorts(); j++) {
                    port = pin->pinPort(j);
                    fprintf(fout, "\n  + PORT");
                    for (i = 0; i < port->numLayer(); i++) {
                       fprintf(fout, "\n     + LAYER %s ",
                               port->layer(i));
                       if (port->layerMask(i))
                           fprintf(fout, "MASK %d ",
                                   port->layerMask(i));
                       if (port->hasLayerSpacing(i))
                         fprintf(fout, "SPACING %d ",
                                 port->layerSpacing(i));
                       if (port->hasLayerDesignRuleWidth(i))
                         fprintf(fout, "DESIGNRULEWIDTH %d ",
                                 port->layerDesignRuleWidth(i));
                       port->bounds(i, &xl, &yl, &xh, &yh);
                       fprintf(fout, "%d %d %d %d ", xl, yl, xh, yh);
                    }
                    for (i = 0; i < port->numPolygons(); i++) {
                       fprintf(fout, "\n     + POLYGON %s ",
                               port->polygonName(i));
                       if (port->polygonMask(i))
                         fprintf(fout, "MASK %d ",
                                 port->polygonMask(i));
                       if (port->hasPolygonSpacing(i))
                         fprintf(fout, "SPACING %d ",
                                port->polygonSpacing(i));
                       if (port->hasPolygonDesignRuleWidth(i))
                         fprintf(fout, "DESIGNRULEWIDTH %d ",
                                port->polygonDesignRuleWidth(i));
                       points = port->getPolygon(i);
                       for (k = 0; k < points.numPoints; k++)
                         fprintf(fout, "( %d %d ) ", points.x[k], points.y[k]);
                    }
                    for (i = 0; i < port->numVias(); i++) {
                        if (port->viaTopMask(i) || port->viaCutMask(i)
                            || port->viaBottomMask(i)) {
                            fprintf(fout, "\n     + VIA %s MASK %d%d%d ( %d %d ) ",
                                port->viaName(i),
                                port->viaTopMask(i),
                                port->viaCutMask(i),
                                port->viaBottomMask(i),
                                port->viaPtX(i),
                                port->viaPtY(i));
                        } else {
                            fprintf(fout, "\n     + VIA %s ( %d %d ) ",
                               port->viaName(i),
                               port->viaPtX(i),
                               port->viaPtY(i));
                        }
                    }
                    if (port->hasPlacement()) {
                       if (port->isPlaced()) {
                          fprintf(fout, "\n     + PLACED ");
                          fprintf(fout, "( %d %d ) %s ",
                             port->placementX(),
                             port->placementY(),
                             orientStr(port->orient()));
                       }
                       if (port->isCover()) {
                          fprintf(fout, "\n     + COVER ");
                          fprintf(fout, "( %d %d ) %s ",
                             port->placementX(),
                             port->placementY(),
                             orientStr(port->orient()));
                       }
                       if (port->isFixed()) {
                          fprintf(fout, "\n     + FIXED ");
                          fprintf(fout, "( %d %d ) %s ",
                             port->placementX(),
                             port->placementY(),
                             orientStr(port->orient()));
                       }
                    }
                }
             }
             if (pin->hasPlacement()) {
                 if (pin->isPlaced()) {
                     fprintf(fout, "\n  + PLACED ");
                     fprintf(fout, "( %d %d ) %s ", pin->placementX(),
                         pin->placementY(),
                         orientStr(pin->orient()));
                }
                 if (pin->isCover()) {
                     fprintf(fout, "\n  + COVER ");
                     fprintf(fout, "( %d %d ) %s ", pin->placementX(),
                         pin->placementY(),
                         orientStr(pin->orient()));
                 }
                 if (pin->isFixed()) {
                     fprintf(fout, "\n  + FIXED ");
                     fprintf(fout, "( %d %d ) %s ", pin->placementX(),
                         pin->placementY(),
                         orientStr(pin->orient()));
                 }
                 if (pin->isUnplaced())
                     fprintf(fout, "\n  + UNPLACED ");
             }
             if (pin->hasSpecial()) {
                 fprintf(fout, "+ SPECIAL ");
             }
             if (pin->hasAPinPartialMetalArea()) {
                 for (i = 0; i < pin->numAPinPartialMetalArea(); i++) {
                    fprintf(fout, "ANTENNAPINPARTIALMETALAREA %d",
                            pin->APinPartialMetalArea(i));
                    if (*(pin->APinPartialMetalAreaLayer(i)))
                        fprintf(fout, " LAYER %s",
                                pin->APinPartialMetalAreaLayer(i));
                    fprintf(fout, "\n");
                 }
             }
             if (pin->hasAPinPartialMetalSideArea()) {
                 for (i = 0; i < pin->numAPinPartialMetalSideArea(); i++) {
                    fprintf(fout, "ANTENNAPINPARTIALMETALSIDEAREA %d",
                            pin->APinPartialMetalSideArea(i));
                    if (*(pin->APinPartialMetalSideAreaLayer(i)))
                        fprintf(fout, " LAYER %s",
                            pin->APinPartialMetalSideAreaLayer(i));
                    fprintf(fout, "\n");
                 }
             }
             if (pin->hasAPinDiffArea()) {
                 for (i = 0; i < pin->numAPinDiffArea(); i++) {
                    fprintf(fout, "ANTENNAPINDIFFAREA %d", pin->APinDiffArea(i));
                    if (*(pin->APinDiffAreaLayer(i)))
                        fprintf(fout, " LAYER %s", pin->APinDiffAreaLayer(i));
                    fprintf(fout, "\n");
                 }
             }
             if (pin->hasAPinPartialCutArea()) {
                 for (i = 0; i < pin->numAPinPartialCutArea(); i++) {
                    fprintf(fout, "ANTENNAPINPARTIALCUTAREA %d",
                            pin->APinPartialCutArea(i));
                    if (*(pin->APinPartialCutAreaLayer(i)))
                        fprintf(fout, " LAYER %s", pin->APinPartialCutAreaLayer(i));
                    fprintf(fout, "\n");
                 }
             }

             for (j = 0; j < pin->numAntennaModel(); j++) {
                aModel = pin->antennaModel(j);

                fprintf(fout, "ANTENNAMODEL %s\n",
                        aModel->antennaOxide());

                if (aModel->hasAPinGateArea()) {
                    for (i = 0; i < aModel->numAPinGateArea();
                       i++) {
                       fprintf(fout, "ANTENNAPINGATEAREA %d",
                               aModel->APinGateArea(i));
                       if (aModel->hasAPinGateAreaLayer(i))
                           fprintf(fout, " LAYER %s", aModel->APinGateAreaLayer(i));
                       fprintf(fout, "\n");
                    }
                }
                if (aModel->hasAPinMaxAreaCar()) {
                    for (i = 0;
                       i < aModel->numAPinMaxAreaCar(); i++) {
                       fprintf(fout, "ANTENNAPINMAXAREACAR %d",
                               aModel->APinMaxAreaCar(i));
                       if (aModel->hasAPinMaxAreaCarLayer(i))
                           fprintf(fout,
                               " LAYER %s", aModel->APinMaxAreaCarLayer(i));
                       fprintf(fout, "\n");
                    }
                }
                if (aModel->hasAPinMaxSideAreaCar()) {
                    for (i = 0;
                         i < aModel->numAPinMaxSideAreaCar();
                         i++) {
                       fprintf(fout, "ANTENNAPINMAXSIDEAREACAR %d",
                               aModel->APinMaxSideAreaCar(i));
                       if (aModel->hasAPinMaxSideAreaCarLayer(i))
                           fprintf(fout,
                               " LAYER %s", aModel->APinMaxSideAreaCarLayer(i));
                       fprintf(fout, "\n");
                    }
                }
                if (aModel->hasAPinMaxCutCar()) {
                    for (i = 0; i < aModel->numAPinMaxCutCar();
                       i++) {
                       fprintf(fout, "ANTENNAPINMAXCUTCAR %d",
                           aModel->APinMaxCutCar(i));
                       if (aModel->hasAPinMaxCutCarLayer(i))
                           fprintf(fout, " LAYER %s",
                           aModel->APinMaxCutCarLayer(i));
                       fprintf(fout, "\n");
                    }
                }
             }
             fprintf(fout, ";\n");
             --numObjs;
             //if (numObjs <= 0)
             //    fprintf(fout, "END PINS\n");
         }
         break;
  case defrDefaultCapCbkType :
         i = (long)cl;
         fprintf(fout, "DEFAULTCAP %d\n", i);
         numObjs = i;
         break;
  case defrRowCbkType :
         row = (defiRow*)cl;
         fprintf(fout, "ROW %s %s %.0f %.0f %s ", ignoreRowNames ? "XXX" : row->name(),
                 row->macro(), row->x(), row->y(),
                 orientStr(row->orient()));
         if (row->hasDo()) {
             fprintf(fout, "DO %g BY %g ",
                     row->xNum(), row->yNum());
             if (row->hasDoStep())
                 fprintf(fout, "STEP %g %g\n ;\n",
                         row->xStep(), row->yStep());
             else
                 fprintf(fout, "\n ;\n");
         } else
            fprintf(fout, "\n ;\n");
         if (row->numProps() > 0) {
            for (i = 0; i < row->numProps(); i++) {
                fprintf(fout, "  + PROPERTY %s %s ",
                        row->propName(i),
                        row->propValue(i));
                // BX 180910 DEF read issue (turned out not here)
                switch (row->propType(i)) {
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
            }
            fprintf(fout, "\n ;\n");
         }
         break;
  case defrTrackCbkType :
         track = (defiTrack*)cl;
   if (track->firstTrackMask()) {
      if (track->sameMask()) {
    fprintf(fout, "TRACKS %s %g DO %g STEP %g MASK %d SAMEMASK LAYER ",
                 track->macro(), track->x(),
                 track->xNum(), track->xStep(),
           track->firstTrackMask());
      } else {
    fprintf(fout, "TRACKS %s %g DO %g STEP %g MASK %d LAYER ",
                 track->macro(), track->x(),
                 track->xNum(), track->xStep(),
           track->firstTrackMask());
      }
   } else {
      fprintf(fout, "TRACKS %s %g DO %g STEP %g LAYER ",
                 track->macro(), track->x(),
                 track->xNum(), track->xStep());
   }
         for (i = 0; i < track->numLayers(); i++)
            fprintf(fout, "%s ", track->layer(i));
         fprintf(fout, ";\n");
         break;
  case defrGcellGridCbkType :
         gcg = (defiGcellGrid*)cl;
         fprintf(fout, "GCELLGRID %s %d DO %d STEP %g ;\n",
                 gcg->macro(), gcg->x(),
                 gcg->xNum(), gcg->xStep());
         break;
  case defrViaCbkType :
         via = (defiVia*)cl;
         if (testDebugPrint) {
             via->print(fout);
         } else {
             fprintf(fout, "- %s \n", via->name());
             if (via->hasPattern())
                 fprintf(fout, "+ PATTERNNAME %s ", via->pattern());
             for (i = 0; i < via->numLayers(); i++) {
                 via->layer(i, &name, &xl, &yl, &xh, &yh);
                 int rectMask = via->rectMask(i);

                 if (rectMask) {
                     fprintf(fout, "+ RECT %s + MASK %d ( %d %d ) ( %d %d ) \n",
                             name, rectMask, xl, yl, xh, yh);
                 } else {
                     fprintf(fout, "+ RECT %s ( %d %d ) ( %d %d ) \n",
                             name, xl, yl, xh, yh);
                 }
             }
             // POLYGON
             if (via->numPolygons()) {
                 struct defiPoints points;
                 for (i = 0; i < via->numPolygons(); i++) {
                     int polyMask = via->polyMask(i);

                     if (polyMask) {
                         fprintf(fout, "\n  + POLYGON %s + MASK %d ",
                                 via->polygonName(i), polyMask);
                     } else {
                         fprintf(fout, "\n  + POLYGON %s ", via->polygonName(i));
                     }
                     points = via->getPolygon(i);
                     for (j = 0; j < points.numPoints; j++)
                         fprintf(fout, "%d %d ", points.x[j], points.y[j]);
                 }
             }
             fprintf(fout, " \n");
             if (via->hasViaRule()) {
                 char *vrn, *bl, *cl, *tl;
                 int xs, ys, xcs, ycs, xbe, ybe, xte, yte;
                 int cr, cc, xo, yo, xbo, ybo, xto, yto;
                 (void)via->viaRule(&vrn, &xs, &ys, &bl, &cl, &tl, &xcs,
                                             &ycs, &xbe, &ybe, &xte, &yte);
                 fprintf(fout, "+ VIARULE %s\n", ignoreViaNames ? "XXX" : vrn);
                 fprintf(fout, "  + CUTSIZE %d %d\n", xs, ys);
                 fprintf(fout, "  + LAYERS %s %s %s\n", bl, cl, tl);
                 fprintf(fout, "  + CUTSPACING %d %d\n", xcs, ycs);
                 fprintf(fout, "  + ENCLOSURE %d %d %d %d\n", xbe, ybe, xte, yte);
                 if (via->hasRowCol()) {
                    (void)via->rowCol(&cr, &cc);
                    fprintf(fout, "  + ROWCOL %d %d\n", cr, cc);
                 }
                 if (via->hasOrigin()) {
                    (void)via->origin(&xo, &yo);
                    fprintf(fout, "  + ORIGIN %d %d\n", xo, yo);
                 }
                 if (via->hasOffset()) {
                    (void)via->offset(&xbo, &ybo, &xto, &yto);
                    fprintf(fout, "  + OFFSET %d %d %d %d\n", xbo, ybo, xto, yto);
                 }
                 if (via->hasCutPattern())
                    fprintf(fout, "  + PATTERN %s\n", via->cutPattern());
             }
             fprintf(fout, " ;\n");
             --numObjs;
             if (numObjs <= 0)
                 fprintf(fout, "END VIAS\n");
         }
         break;
  case defrRegionCbkType :
         re = (defiRegion*)cl;
         fprintf(fout, "- %s ", re->name());
         for (i = 0; i < re->numRectangles(); i++)
             fprintf(fout, "( %d %d ) ( %d %d ) ", re->xl(i),
                     re->yl(i), re->xh(i),
                     re->yh(i));
         if (re->hasType())
             fprintf(fout, "+ TYPE %s\n", re->type());
         if (re->numProps()) {
             for (i = 0; i < re->numProps(); i++) {
                 fprintf(fout, "+ PROPERTY %s %s ", re->propName(i),
                         re->propValue(i));
                  // BX 180910 DEF read issue (not here)
                  switch (re->propType(i)) {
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
             }
         }
         fprintf(fout, ";\n");
         --numObjs;
         if (numObjs <= 0) {
             fprintf(fout, "END REGIONS\n");
         }
         break;
  case defrGroupNameCbkType :
         if ((char*)cl) {
             fprintf(fout, "- %s", (char*)cl);
         }
         break;
  case defrGroupMemberCbkType :
         if ((char*)cl) {
             fprintf(fout, " %s", (char*)cl);
         }
         break;
  case defrComponentMaskShiftLayerCbkType :
         return compMSL(c, static_cast<defiComponentMaskShiftLayer*>(cl), ud);
  case defrGroupCbkType :
         group = (defiGroup*)cl;
         if (group->hasMaxX() | group->hasMaxY()
             | group->hasPerim()) {
             fprintf(fout, "\n  + SOFT ");
             if (group->hasPerim())
                 fprintf(fout, "MAXHALFPERIMETER %d ",
                         group->perim());
             if (group->hasMaxX())
                 fprintf(fout, "MAXX %d ", group->maxX());
             if (group->hasMaxY())
                 fprintf(fout, "MAXY %d ", group->maxY());
         }
         if (group->hasRegionName())
             fprintf(fout, "\n  + REGION %s ", group->regionName());
         if (group->hasRegionBox()) {
             int *gxl, *gyl, *gxh, *gyh;
             int size;
             group->regionRects(&size, &gxl, &gyl, &gxh, &gyh);
             for (i = 0; i < size; i++)
                 fprintf(fout, "REGION %d %d %d %d ", gxl[i], gyl[i],
                         gxh[i], gyh[i]);
         }
         if (group->numProps()) {
             for (i = 0; i < group->numProps(); i++) {
                 fprintf(fout, "\n  + PROPERTY %s %s ",
                         group->propName(i),
                         group->propValue(i));
                 switch (group->propType(i)) {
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
             }
         }
         fprintf(fout, " ;\n");
         --numObjs;
         if (numObjs <= 0)
             fprintf(fout, "END GROUPS\n");
         break;
  case defrScanchainCbkType :
         sc = (defiScanchain*)cl;
         fprintf(fout, "- %s\n", sc->name());
         if (sc->hasStart()) {
             sc->start(&a1, &b1);
             fprintf(fout, "  + START %s %s\n", a1, b1);
         }
         if (sc->hasStop()) {
             sc->stop(&a1, &b1);
             fprintf(fout, "  + STOP %s %s\n", a1, b1);
         }
         if (sc->hasCommonInPin() ||
             sc->hasCommonOutPin()) {
             fprintf(fout, "  + COMMONSCANPINS ");
             if (sc->hasCommonInPin())
                fprintf(fout, " ( IN %s ) ", sc->commonInPin());
             if (sc->hasCommonOutPin())
                fprintf(fout, " ( OUT %s ) ",sc->commonOutPin());
             fprintf(fout, "\n");
         }
         if (sc->hasFloating()) {
            sc->floating(&size, &inst, &inPin, &outPin, &bits);
            if (size > 0)
                fprintf(fout, "  + FLOATING\n");
            for (i = 0; i < size; i++) {
                fprintf(fout, "    %s ", inst[i]);
                if (inPin[i])
                   fprintf(fout, "( IN %s ) ", inPin[i]);
                if (outPin[i])
                   fprintf(fout, "( OUT %s ) ", outPin[i]);
                if (bits[i] != -1)
                   fprintf(fout, "( BITS %d ) ", bits[i]);
                fprintf(fout, "\n");
            }
         }

         if (sc->hasOrdered()) {
            for (i = 0; i < sc->numOrderedLists(); i++) {
                sc->ordered(i, &size, &inst, &inPin, &outPin,
                                           &bits);
                if (size > 0)
                    fprintf(fout, "  + ORDERED\n");
                for (j = 0; j < size; j++) {
                    fprintf(fout, "    %s ", inst[j]);
                    if (inPin[j])
                       fprintf(fout, "( IN %s ) ", inPin[j]);
                    if (outPin[j])
                       fprintf(fout, "( OUT %s ) ", outPin[j]);
                    if (bits[j] != -1)
                       fprintf(fout, "( BITS %d ) ", bits[j]);
                    fprintf(fout, "\n");
                }
            }
         }

         if (sc->hasPartition()) {
            fprintf(fout, "  + PARTITION %s ",
                    sc->partitionName());
            if (sc->hasPartitionMaxBits())
              fprintf(fout, "MAXBITS %d ",
                      sc->partitionMaxBits());
         }
         fprintf(fout, ";\n");
         --numObjs;
         if (numObjs <= 0)
             fprintf(fout, "END SCANCHAINS\n");
         break;
  case defrIOTimingCbkType :
         iot = (defiIOTiming*)cl;
         fprintf(fout, "- ( %s %s )\n", iot->inst(),
                 iot->pin());
         if (iot->hasSlewRise())
             fprintf(fout, "  + RISE SLEWRATE %g %g\n",
                     iot->slewRiseMin(),
                     iot->slewRiseMax());
         if (iot->hasSlewFall())
             fprintf(fout, "  + FALL SLEWRATE %g %g\n",
                     iot->slewFallMin(),
                     iot->slewFallMax());
         if (iot->hasVariableRise())
             fprintf(fout, "  + RISE VARIABLE %g %g\n",
                     iot->variableRiseMin(),
                     iot->variableRiseMax());
         if (iot->hasVariableFall())
             fprintf(fout, "  + FALL VARIABLE %g %g\n",
                     iot->variableFallMin(),
                     iot->variableFallMax());
         if (iot->hasCapacitance())
             fprintf(fout, "  + CAPACITANCE %g\n",
                     iot->capacitance());
         if (iot->hasDriveCell()) {
             fprintf(fout, "  + DRIVECELL %s ",
                     iot->driveCell());
             if (iot->hasFrom())
                 fprintf(fout, "  FROMPIN %s ",
                         iot->from());
             if (iot->hasTo())
                 fprintf(fout, "  TOPIN %s ",
                         iot->to());
             if (iot->hasParallel())
                 fprintf(fout, "PARALLEL %g",
                         iot->parallel());
             fprintf(fout, "\n");
         }
         fprintf(fout, ";\n");
         --numObjs;
         if (numObjs <= 0)
             fprintf(fout, "END IOTIMINGS\n");
         break;
  case defrFPCCbkType :
         fpc = (defiFPC*)cl;
         fprintf(fout, "- %s ", fpc->name());
         if (fpc->isVertical())
             fprintf(fout, "VERTICAL ");
         if (fpc->isHorizontal())
             fprintf(fout, "HORIZONTAL ");
         if (fpc->hasAlign())
             fprintf(fout, "ALIGN ");
         if (fpc->hasMax())
             fprintf(fout, "%g ", fpc->alignMax());
         if (fpc->hasMin())
             fprintf(fout, "%g ", fpc->alignMin());
         if (fpc->hasEqual())
             fprintf(fout, "%g ", fpc->equal());
         for (i = 0; i < fpc->numParts(); i++) {
             fpc->getPart(i, &corner, &typ, &name);
             if (corner == 'B')
                 fprintf(fout, "BOTTOMLEFT ");
             else
                 fprintf(fout, "TOPRIGHT ");
             if (typ == 'R')
                 fprintf(fout, "ROWS %s ", name);
             else
                 fprintf(fout, "COMPS %s ", name);
         }
         fprintf(fout, ";\n");
         --numObjs;
         if (numObjs <= 0)
             fprintf(fout, "END FLOORPLANCONSTRAINTS\n");
         break;
  case defrTimingDisableCbkType :
         td = (defiTimingDisable*)cl;
         printTimingDisable(td);
         break;
  case defrPartitionCbkType :
         part = (defiPartition*)cl;
         fprintf(fout, "- %s ", part->name());
         if (part->isSetupRise() |
             part->isSetupFall() |
             part->isHoldRise() |
             part->isHoldFall()) {
             // has turnoff
             fprintf(fout, "TURNOFF ");
             if (part->isSetupRise())
                 fprintf(fout, "SETUPRISE ");
             if (part->isSetupFall())
                 fprintf(fout, "SETUPFALL ");
             if (part->isHoldRise())
                 fprintf(fout, "HOLDRISE ");
             if (part->isHoldFall())
                 fprintf(fout, "HOLDFALL ");
         }
         itemT = part->itemType();
         dir = part->direction();
         if (strcmp(itemT, "CLOCK") == 0) {
             if (dir == 'T')    // toclockpin
                 fprintf(fout, "+ TOCLOCKPIN %s %s ",
                         part->instName(),
                         part->pinName());
             if (dir == 'F')    // fromclockpin
                 fprintf(fout, "+ FROMCLOCKPIN %s %s ",
                         part->instName(),
                         part->pinName());
             if (part->hasMin())
                 fprintf(fout, "MIN %g %g ",
                         part->partitionMin(),
                         part->partitionMax());
             if (part->hasMax())
                 fprintf(fout, "MAX %g %g ",
                         part->partitionMin(),
                         part->partitionMax());
             fprintf(fout, "PINS ");
             for (i = 0; i < part->numPins(); i++)
                  fprintf(fout, "%s ", part->pin(i));
         } else if (strcmp(itemT, "IO") == 0) {
             if (dir == 'T')    // toiopin
                 fprintf(fout, "+ TOIOPIN %s %s ",
                         part->instName(),
                         part->pinName());
             if (dir == 'F')    // fromiopin
                 fprintf(fout, "+ FROMIOPIN %s %s ",
                         part->instName(),
                         part->pinName());
         } else if (strcmp(itemT, "COMP") == 0) {
             if (dir == 'T')    // tocomppin
                 fprintf(fout, "+ TOCOMPPIN %s %s ",
                         part->instName(),
                         part->pinName());
             if (dir == 'F')    // fromcomppin
                 fprintf(fout, "+ FROMCOMPPIN %s %s ",
                         part->instName(),
                         part->pinName());
         }
         fprintf(fout, ";\n");
         --numObjs;
         if (numObjs <= 0)
             fprintf(fout, "END PARTITIONS\n");
         break;

  case defrPinPropCbkType :
         pprop = (defiPinProp*)cl;
         if (pprop->isPin())
            fprintf(fout, "- PIN %s ", pprop->pinName());
         else
            fprintf(fout, "- %s %s ",
                    pprop->instName(),
                    pprop->pinName());
         fprintf(fout, ";\n");
         if (pprop->numProps() > 0) {
            for (i = 0; i < pprop->numProps(); i++) {
                fprintf(fout, "  + PROPERTY %s %s ",
                        pprop->propName(i),
                        pprop->propValue(i));
                // BX 180910 DEF read issue (not this..)
                switch (pprop->propType(i)) {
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
            }
            fprintf(fout, ";\n");
         }
         --numObjs;
         if (numObjs <= 0)
             fprintf(fout, "END PINPROPERTIES\n");
         break;
  case defrBlockageCbkType :
         block = (defiBlockage*)cl;
         if (testDebugPrint) {
             block->print(fout);
         } else {
             if (block->hasLayer()) {
                fprintf(fout, "- LAYER %s\n", block->layerName());
                if (block->hasComponent())
                   fprintf(fout, "   + COMPONENT %s\n",
                           block->layerComponentName());
                if (block->hasSlots())
                   fprintf(fout, "   + SLOTS\n");
                if (block->hasFills())
                   fprintf(fout, "   + FILLS\n");
                if (block->hasPushdown())
                   fprintf(fout, "   + PUSHDOWN\n");
                if (block->hasExceptpgnet())
                   fprintf(fout, "   + EXCEPTPGNET\n");
                if (block->hasMask())
                   fprintf(fout, "   + MASK %d\n", block->mask());
                if (block->hasSpacing())
                   fprintf(fout, "   + SPACING %d\n",
                           block->minSpacing());
                if (block->hasDesignRuleWidth())
                   fprintf(fout, "   + DESIGNRULEWIDTH %d\n",
                           block->designRuleWidth());
             }
             else if (block->hasPlacement()) {
                fprintf(fout, "- PLACEMENT\n");
                if (block->hasSoft())
                   fprintf(fout, "   + SOFT\n");
                if (block->hasPartial())
                   fprintf(fout, "   + PARTIAL %g\n",
                           block->placementMaxDensity());
                if (block->hasComponent())
                   fprintf(fout, "   + COMPONENT %s\n",
                           block->placementComponentName());
                if (block->hasPushdown())
                   fprintf(fout, "   + PUSHDOWN\n");
             }

             for (i = 0; i < block->numRectangles(); i++) {
                fprintf(fout, "   RECT ( %d %d ) ( %d %d )\n",
                        block->xl(i), block->yl(i),
                        block->xh(i), block->yh(i));
             }

             for (i = 0; i < block->numPolygons(); i++) {
                fprintf(fout, "   POLYGON ");
                points = block->getPolygon(i);
                for (j = 0; j < points.numPoints; j++)
                   fprintf(fout, "%d %d ", points.x[j], points.y[j]);
                fprintf(fout, "\n");
             }
             fprintf(fout, ";\n");
             --numObjs;
             if (numObjs <= 0)
                 fprintf(fout, "END BLOCKAGES\n");
         }
         break;
  case defrSlotCbkType :
         slots = (defiSlot*)cl;
         if (slots->hasLayer())
            fprintf(fout, "- LAYER %s\n", slots->layerName());

         for (i = 0; i < slots->numRectangles(); i++) {
            fprintf(fout, "   RECT %d %d %d %d\n",
                    slots->xl(i), slots->yl(i),
                    slots->xh(i), slots->yh(i));
         }
         for (i = 0; i < slots->numPolygons(); i++) {
            fprintf(fout, "   POLYGON ");
            points = slots->getPolygon(i);
            for (j = 0; j < points.numPoints; j++)
              fprintf(fout, "%d %d ", points.x[j], points.y[j]);
            fprintf(fout, ";\n");
         }
         fprintf(fout, ";\n");
         --numObjs;
         if (numObjs <= 0)
             fprintf(fout, "END SLOTS\n");
         break;
  case defrFillCbkType :
         fills = (defiFill*)cl;
         if (testDebugPrint) {
              fills->print(fout);
         } else {
             if (fills->hasLayer()) {
                fprintf(fout, "- LAYER %s", fills->layerName());
                if (fills->layerMask()) {
                    fprintf(fout, " + MASK %d", fills->layerMask());
                }
                if (fills->hasLayerOpc())
                   fprintf(fout, " + OPC");
                fprintf(fout, "\n");

                for (i = 0; i < fills->numRectangles(); i++) {
                   fprintf(fout, "   RECT %d %d %d %d\n",
                           fills->xl(i), fills->yl(i),
                           fills->xh(i), fills->yh(i));
                }
                for (i = 0; i < fills->numPolygons(); i++) {
                   fprintf(fout, "   POLYGON ");
                   points = fills->getPolygon(i);
                   for (j = 0; j < points.numPoints; j++)
                     fprintf(fout, "%d %d ", points.x[j], points.y[j]);
                   fprintf(fout, ";\n");
                }
                fprintf(fout, ";\n");
             }
             --numObjs;
             if (fills->hasVia()) {
                fprintf(fout, "- VIA %s", fills->viaName());
                if (fills->viaTopMask() || fills->viaCutMask()
                    || fills->viaBottomMask()) {
                    fprintf(fout, " + MASK %d%d%d",
                    fills->viaTopMask(),
                           fills->viaCutMask(),
                           fills->viaBottomMask());
                }
                if (fills->hasViaOpc())
                   fprintf(fout, " + OPC");
                fprintf(fout, "\n");

                for (i = 0; i < fills->numViaPts(); i++) {
                   points = fills->getViaPts(i);
                   for (j = 0; j < points.numPoints; j++)
                      fprintf(fout, " %d %d", points.x[j], points.y[j]);
                   fprintf(fout, ";\n");
                }
                fprintf(fout, ";\n");
             }
             if (numObjs <= 0)
                 fprintf(fout, "END FILLS\n");
         }
         break;
  case defrStylesCbkType : {
         struct defiPoints points;
         styles = (defiStyles*)cl;
         fprintf(fout, "- STYLE %d ", styles->style());
         points = styles->getPolygon();
         for (j = 0; j < points.numPoints; j++)
            fprintf(fout, "%d %d ", points.x[j], points.y[j]);
         fprintf(fout, ";\n");
         --numObjs;
         if (numObjs <= 0)
             fprintf(fout, "END STYLES\n");
         break;
  }

  default: fprintf(fout, "BOGUS callback to cls.\n"); return 1;
  }
  return 0;
}


#pragma GCC diagnostic pop
