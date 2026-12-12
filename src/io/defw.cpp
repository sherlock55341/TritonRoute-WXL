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

#include <cerrno>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <sys/stat.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
// #include <fstream>
#ifndef WIN32
#   include <unistd.h>
#endif /* not WIN32 */
#include "defrReader.hpp"
#include "defwWriterCalls.hpp"
#include "defiAlias.hpp"
#include "io/io.h"
#include "io/ReferenceDef.h"
#include "global.h"
#include "frBaseTypes.h"
#include "db/obj/frShape.h"
#include "db/obj/frVia.h"
#include "io/defw_internal.h"

#pragma GCC diagnostic push
// turn off the specific warning. Can also use "-Wall"
#pragma GCC diagnostic ignored "-Wformat="
#pragma GCC diagnostic ignored "-Wformat-extra-args"
// turn the warnings back on

//using namespace std;
using namespace fr;

// Global variables
FILE* fout;
io::Writer* userData;
int numObjs;
int isSumSet;      // to keep track if within SUM
int isProp = 0;    // for PROPERTYDEFINITIONS
int begOperand;    // to keep track for constraint, to print - as the 1st char
double curVer = 0;
int ignoreRowNames = 0;
int ignoreViaNames = 0;
int testDebugPrint = 0;  // test for ccr1488696

// TX_DIR:TRANSLATION ON

void myLogFunction(const char* errMsg){
   fprintf(fout, "ERROR: found error: %s\n", errMsg);
}

void myWarningLogFunction(const char* errMsg){
   fprintf(fout, "WARNING: found error: %s\n", errMsg);
}

void dataError() {
  fprintf(fout, "ERROR: returned user data is not correct!\n");
}

void checkType(defrCallbackType_e c) {
  if (c >= 0 && c <= defrDesignEndCbkType) {
    // OK
  } else {
    fprintf(fout, "ERROR: callback type is out of bounds!\n");
  }
}


int done(defrCallbackType_e c, void*, defiUserData ud) {
  checkType(c);
  if (ud != userData) dataError();
  fprintf(fout, "END DESIGN\n");
  return 0;
}

int endfunc(defrCallbackType_e c, void*, defiUserData ud) {
  checkType(c);
  if (ud != userData) dataError();
  if (c == defrSNetEndCbkType) {
    fprintf(fout, "END SPECIALNETS\n");
  } else if (c == defrPinEndCbkType) {
    fprintf(fout, "END PINS\n");
  } else if (c == defrNetEndCbkType) {
    fprintf(fout, "END NETS\n");
  } else if (c == defrTimingDisablesEndCbkType) {
    fprintf(fout, "END TIMINGDISABLES\n");
  }
  return 0;
}


char* orientStr(int orient) {
  switch (orient) {
      case 0: return ((char*)"N");
      case 1: return ((char*)"W");
      case 2: return ((char*)"S");
      case 3: return ((char*)"E");
      case 4: return ((char*)"FN");
      case 5: return ((char*)"FW");
      case 6: return ((char*)"FS");
      case 7: return ((char*)"FE");
  };
  return ((char*)"BOGUS");
}

int compMSL(defrCallbackType_e c, defiComponentMaskShiftLayer* co, defiUserData ud) {
  int i;

  checkType(c);
  if (ud != userData) dataError();

    if (co->numMaskShiftLayers()) {
  fprintf(fout, "\nCOMPONENTMASKSHIFT ");
  
  for (i = 0; i < co->numMaskShiftLayers(); i++) {
           fprintf(fout, "%s ", co->maskShiftLayer(i));
  }
  fprintf(fout, ";\n");
    }

  return 0;
}

int compf(defrCallbackType_e c, defiComponent* co, defiUserData ud) {
  if (testDebugPrint) {
      co->print(fout);
  } else {
      int i;

      checkType(c);
      if (ud != userData) dataError();
    //  missing GENERATE, FOREIGN
        fprintf(fout, "- %s %s ", co->id(),
                co->name());
    //    co->changeIdAndName("idName", "modelName");
    //    fprintf(fout, "%s %s ", co->id(),
    //            co->name());
        if (co->hasNets()) {
            for (i = 0; i < co->numNets(); i++)
                 fprintf(fout, "%s ", co->net(i));
        }
        if (co->hasSource())
            fprintf(fout, "+ SOURCE %s ", co->source());
        if (co->isFixed()) 
            fprintf(fout, "+ FIXED ( %d %d ) %s ",
                    co->placementX(),
                    co->placementY(),
                    //orientStr(co->placementOrient()));
                    co->placementOrientStr());
        if (co->isCover()) 
            fprintf(fout, "+ COVER %d %d %s ",
                    co->placementX(),
                    co->placementY(),
                    orientStr(co->placementOrient()));
        if (co->isPlaced()) 
            fprintf(fout,"+ PLACED ( %d %d ) %s ",
                    co->placementX(),
                    co->placementY(),
                    orientStr(co->placementOrient()));
        if (co->isUnplaced()) {
            fprintf(fout,"+ UNPLACED ");
            if ((co->placementX() != -1) ||
                (co->placementY() != -1))
               fprintf(fout,"%d %d %s ",
                       co->placementX(),
                       co->placementY(),
                       orientStr(co->placementOrient()));
        }
        if (co->hasGenerate()) {
            fprintf(fout, "+ GENERATE %s ", co->generateName());
            if (co->macroName() &&
                *(co->macroName()))
               fprintf(fout, "%s ", co->macroName());
        }
        if (co->hasWeight())
            fprintf(fout, "+ WEIGHT %d ", co->weight());
        if (co->hasEEQ())
            fprintf(fout, "+ EEQMASTER %s ", co->EEQ());
        if (co->hasRegionName())
            fprintf(fout, "+ REGION %s ", co->regionName());
        if (co->hasRegionBounds()) {
            int *xl, *yl, *xh, *yh;
            int size;
            co->regionBounds(&size, &xl, &yl, &xh, &yh);
            for (i = 0; i < size; i++) { 
                fprintf(fout, "+ REGION %d %d %d %d \n",
                        xl[i], yl[i], xh[i], yh[i]);
            }
        }
        if (co->maskShiftSize()) {
            fprintf(fout, "+ MASKSHIFT ");

            for (int i = co->maskShiftSize()-1; i >= 0; i--) {
                fprintf(fout, "%d", co->maskShift(i));
            }
            fprintf(fout, "\n");
        }
        if (co->hasHalo()) {
            int left, bottom, right, top;
            (void) co->haloEdges(&left, &bottom, &right, &top);
            fprintf(fout, "+ HALO ");
            if (co->hasHaloSoft())
               fprintf(fout, "SOFT ");
            fprintf(fout, "%d %d %d %d\n", left, bottom, right, top);
        }
        if (co->hasRouteHalo()) {
            fprintf(fout, "+ ROUTEHALO %d %s %s\n", co->haloDist(),
                    co->minLayer(), co->maxLayer());
        }
        if (co->hasForeignName()) {
            fprintf(fout, "+ FOREIGN %s %d %d %s %d ",
                    co->foreignName(), co->foreignX(),
                    co->foreignY(), co->foreignOri(),
                    co->foreignOrient());
        }
        if (co->numProps()) {
            for (i = 0; i < co->numProps(); i++) {
                fprintf(fout, "+ PROPERTY %s %s ", co->propName(i),
                        co->propValue(i));
                // BX 180910 DEF read issue
                switch (co->propType(i)) {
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
        if (numObjs <= 0)
            fprintf(fout, "END COMPONENTS\n");
    }

    return 0;
}


int ndr(defrCallbackType_e c, defiNonDefault* nd, defiUserData ud) {
  // For nondefaultrule
  int i;

  checkType(c);
  if (ud != userData) dataError();
  if (c != defrNonDefaultCbkType)
      fprintf(fout, "BOGUS NONDEFAULTRULE TYPE  ");
  fprintf(fout, "- %s\n", nd->name());
  if (nd->hasHardspacing())
      fprintf(fout, "   + HARDSPACING\n");
  for (i = 0; i < nd->numLayers(); i++) {
    fprintf(fout, "   + LAYER %s", nd->layerName(i));
    fprintf(fout, " WIDTH %d", nd->layerWidthVal(i));
    if (nd->hasLayerDiagWidth(i)) 
      fprintf(fout, " DIAGWIDTH %d",
              nd->layerDiagWidthVal(i));
    if (nd->hasLayerSpacing(i)) 
      fprintf(fout, " SPACING %d", nd->layerSpacingVal(i));
    if (nd->hasLayerWireExt(i)) 
      fprintf(fout, " WIREEXT %d", nd->layerWireExtVal(i));
    fprintf(fout, "\n");
  }
  for (i = 0; i < nd->numVias(); i++)
    fprintf(fout, "   + VIA %s\n", nd->viaName(i));
  for (i = 0; i < nd->numViaRules(); i++)
    fprintf(fout, "   + VIARULE %s\n", ignoreViaNames ? "XXX" : nd->viaRuleName(i));
  for (i = 0; i < nd->numMinCuts(); i++)
    fprintf(fout, "   + MINCUTS %s %d\n", nd->cutLayerName(i),
            nd->numCuts(i));
  for (i = 0; i < nd->numProps(); i++) {
    fprintf(fout, "   + PROPERTY %s %s ", nd->propName(i),
            nd->propValue(i));
    switch (nd->propType(i)) {
      case 'R': fprintf(fout, "REAL\n");
                break;
      case 'I': fprintf(fout, "INTEGER\n");
                break;
      case 'S': fprintf(fout, "STRING\n");
                break;
      case 'Q': fprintf(fout, "QUOTESTRING\n");
                break;
      case 'N': fprintf(fout, "NUMBER\n");
                break;
    }
  }
  fprintf(fout, " ;\n");
  --numObjs;
  if (numObjs <= 0)
    fprintf(fout, "END NONDEFAULTRULES\n");
  return 0;
}

int tname(defrCallbackType_e c, const char* string, defiUserData ud) {
  checkType(c);
  if (ud != userData) dataError();
  fprintf(fout, "TECHNOLOGY %s ;\n", string);
  return 0;
}

int dname(defrCallbackType_e c, const char* string, defiUserData data) {
  // std::cout << "dname1\n";
  // checkType(c);
  // if (ud != userData) dataError();
  fprintf(fout, "DESIGN %s ;\n", string);
  // std::cout << "dname2\n";
  return 0;
}


char* address(const char* in) {
  return ((char*)in);
}

int cs(defrCallbackType_e c, int num, defiUserData ud) {
  char* name;

  checkType(c);

  if (ud != userData) dataError();

  switch (c) {
  case defrComponentStartCbkType : name = address("COMPONENTS"); break;
  case defrNetStartCbkType : name = address("NETS"); break;
  case defrStartPinsCbkType : name = address("PINS"); break;
  case defrViaStartCbkType : name = address("VIAS"); break;
  case defrRegionStartCbkType : name = address("REGIONS"); break;
  case defrSNetStartCbkType : name = address("SPECIALNETS"); break;
  case defrGroupsStartCbkType : name = address("GROUPS"); break;
  case defrScanchainsStartCbkType : name = address("SCANCHAINS"); break;
  case defrIOTimingsStartCbkType : name = address("IOTIMINGS"); break;
  case defrFPCStartCbkType : name = address("FLOORPLANCONSTRAINTS"); break;
  case defrTimingDisablesStartCbkType : name = address("TIMINGDISABLES"); break;
  case defrPartitionsStartCbkType : name = address("PARTITIONS"); break;
  case defrPinPropStartCbkType : name = address("PINPROPERTIES"); break;
  case defrBlockageStartCbkType : name = address("BLOCKAGES"); break;
  case defrSlotStartCbkType : name = address("SLOTS"); break;
  case defrFillStartCbkType : name = address("FILLS"); break;
  case defrNonDefaultStartCbkType : name = address("NONDEFAULTRULES"); break;
  case defrStylesStartCbkType : name = address("STYLES"); break;
  default : name = address("BOGUS"); return 1;
  }
  fprintf(fout, "\n%s %d ;\n", name, num);
  numObjs = num;
  return 0;
}

int constraintst(defrCallbackType_e c, int num, defiUserData ud) {
  // Handles both constraints and assertions
  checkType(c);
  if (ud != userData) dataError();
  if (c == defrConstraintsStartCbkType)
      fprintf(fout, "\nCONSTRAINTS %d ;\n\n", num);
  else
      fprintf(fout, "\nASSERTIONS %d ;\n\n", num);
  numObjs = num;
  return 0;
}

void operand(defrCallbackType_e c, defiAssertion* a, int ind) {
  int i, first = 1;
  char* netName;
  char* fromInst, * fromPin, * toInst, * toPin;

  if (a->isSum()) {
      // Sum in operand, recursively call operand
      fprintf(fout, "- SUM ( ");
      a->unsetSum();
      isSumSet = 1;
      begOperand = 0;
      operand (c, a, ind);
      fprintf(fout, ") ");
  } else {
      // operand
      if (ind >= a->numItems()) {
          fprintf(fout, "ERROR: when writing out SUM in Constraints.\n");
          return;
       }
      if (begOperand) {
         fprintf(fout, "- ");
         begOperand = 0;
      }
      for (i = ind; i < a->numItems(); i++) {
          if (a->isNet(i)) {
              a->net(i, &netName);
              if (!first)
                  fprintf(fout, ", "); // print , as separator
              fprintf(fout, "NET %s ", netName); 
          } else if (a->isPath(i)) {
              a->path(i, &fromInst, &fromPin, &toInst,
                                     &toPin);
              if (!first)
                  fprintf(fout, ", ");
              fprintf(fout, "PATH %s %s %s %s ", fromInst, fromPin, toInst,
                      toPin);
          } else if (isSumSet) {
              // SUM within SUM, reset the flag
              a->setSum();
              operand(c, a, i);
          }
          first = 0;
      } 
      
  }
}

int constraint(defrCallbackType_e c, defiAssertion* a, defiUserData ud) {
  // Handles both constraints and assertions

  checkType(c);
  if (ud != userData) dataError();
  if (a->isWiredlogic())
      // Wirelogic
      fprintf(fout, "- WIREDLOGIC %s + MAXDIST %g ;\n",
// Wiredlogic dist is also store in fallMax
//              a->netName(), a->distance());
              a->netName(), a->fallMax());
  else {
      // Call the operand function
      isSumSet = 0;    // reset the global variable
      begOperand = 1;
      operand (c, a, 0);
      // Get the Rise and Fall
      if (a->hasRiseMax())
          fprintf(fout, "+ RISEMAX %g ", a->riseMax());
      if (a->hasFallMax())
          fprintf(fout, "+ FALLMAX %g ", a->fallMax());
      if (a->hasRiseMin())
          fprintf(fout, "+ RISEMIN %g ", a->riseMin());
      if (a->hasFallMin())
          fprintf(fout, "+ FALLMIN %g ", a->fallMin());
      fprintf(fout, ";\n");
  }
  --numObjs;
  if (numObjs <= 0) {
      if (c == defrConstraintCbkType)
          fprintf(fout, "END CONSTRAINTS\n");
      else 
          fprintf(fout, "END ASSERTIONS\n");
  }
  return 0;
}


int propstart(defrCallbackType_e c, void*, defiUserData) {
  checkType(c);
  fprintf(fout, "\nPROPERTYDEFINITIONS\n");
  isProp = 1;

  return 0;
}


int prop(defrCallbackType_e c, defiProp* p, defiUserData ud) {
  checkType(c);
  if (ud != userData) dataError();
  if (strcmp(p->propType(), "design") == 0)
      fprintf(fout, "DESIGN %s ", p->propName());
  else if (strcmp(p->propType(), "net") == 0)
      fprintf(fout, "NET %s ", p->propName());
  else if (strcmp(p->propType(), "component") == 0)
      fprintf(fout, "COMPONENT %s ", p->propName());
  else if (strcmp(p->propType(), "specialnet") == 0)
      fprintf(fout, "SPECIALNET %s ", p->propName());
  else if (strcmp(p->propType(), "group") == 0)
      fprintf(fout, "GROUP %s ", p->propName());
  else if (strcmp(p->propType(), "row") == 0)
      fprintf(fout, "ROW %s ", p->propName());
  else if (strcmp(p->propType(), "componentpin") == 0)
      fprintf(fout, "COMPONENTPIN %s ", p->propName());
  else if (strcmp(p->propType(), "region") == 0)
      fprintf(fout, "REGION %s ", p->propName());
  else if (strcmp(p->propType(), "nondefaultrule") == 0)
      fprintf(fout, "NONDEFAULTRULE %s ", p->propName());
  if (p->dataType() == 'I')
      fprintf(fout, "INTEGER ");
  if (p->dataType() == 'R')
      fprintf(fout, "REAL ");
  if (p->dataType() == 'S')
      fprintf(fout, "STRING ");
  if (p->dataType() == 'Q')
      fprintf(fout, "STRING ");
  if (p->hasRange()) {
      fprintf(fout, "RANGE %g %g ", p->left(),
              p->right());
  }
  if (p->hasNumber())
      fprintf(fout, "%g ", p->number());
  if (p->hasString())
      fprintf(fout, "\"%s\" ", p->string());
  fprintf(fout, ";\n");

  return 0;
}


int propend(defrCallbackType_e c, void*, defiUserData) {
  checkType(c);
  if (isProp) {
      fprintf(fout, "END PROPERTYDEFINITIONS\n\n");
      isProp = 0;
  }

  return 0;
}


int hist(defrCallbackType_e c, const char* h, defiUserData ud) {
  checkType(c);
  defrSetCaseSensitivity(0);
  if (ud != userData) dataError();
  fprintf(fout, "HISTORY %s ;\n", h);
  defrSetCaseSensitivity(1);
  return 0;
}


int an(defrCallbackType_e c, const char* h, defiUserData ud) {
  checkType(c);
  if (ud != userData) dataError();
  fprintf(fout, "ARRAY %s ;\n", h);
  return 0;
}


int fn(defrCallbackType_e c, const char* h, defiUserData ud) {
  checkType(c);
  if (ud != userData) dataError();
  fprintf(fout, "FLOORPLAN %s ;\n", h);
  return 0;
}


int bbn(defrCallbackType_e c, const char* h, defiUserData ud) {
  checkType(c);
  if (ud != userData) dataError();
  fprintf(fout, "BUSBITCHARS \"%s\" ;\n", h);
  return 0;
}


int vers(defrCallbackType_e c, double d, defiUserData ud) {
  checkType(c);
  if (ud != userData) 
      dataError();
  fprintf(fout, "VERSION %g ;\n", d);  
  curVer = d;

  fprintf(fout, "ALIAS alias1 aliasValue1 1 ;\n");
  fprintf(fout, "ALIAS alias2 aliasValue2 0 ;\n");

  return 0;
}


int versStr(defrCallbackType_e c, const char* versionName, defiUserData ud) {
  checkType(c);
  if (ud != userData) dataError();
  //fprintf(fout, "VERSION %s ;\n", versionName);
  fprintf(fout, "VERSION 5.8 ;\n");
  return 0;
}


int unitsFn(defrCallbackType_e c, double d, defiUserData ud) {
  checkType(c);
  if (ud != userData) dataError();
  fprintf(fout, "UNITS DISTANCE MICRONS %g ;\n\n", d);
  return 0;
}


int casesens(defrCallbackType_e c, int d, defiUserData ud) {
  checkType(c);
  if (ud != userData) dataError();
  if (d == 1)
     fprintf(fout, "NAMESCASESENSITIVE ON ;\n", d);
  else
     fprintf(fout, "NAMESCASESENSITIVE OFF ;\n", d);
  return 0;
}


int dn(defrCallbackType_e c, const char* h, defiUserData ud) {
  checkType(c);
  if (ud != userData) dataError();
  fprintf(fout, "DIVIDERCHAR \"%s\" ;\n",h);
  return 0;
}


int ext(defrCallbackType_e t, const char* c, defiUserData ud) {
  char* name;

  checkType(t);
  if (ud != userData) dataError();

  switch (t) {
  case defrNetExtCbkType : name = address("net"); break;
  case defrComponentExtCbkType : name = address("component"); break;
  case defrPinExtCbkType : name = address("pin"); break;
  case defrViaExtCbkType : name = address("via"); break;
  case defrNetConnectionExtCbkType : name = address("net connection"); break;
  case defrGroupExtCbkType : name = address("group"); break;
  case defrScanChainExtCbkType : name = address("scanchain"); break;
  case defrIoTimingsExtCbkType : name = address("io timing"); break;
  case defrPartitionsExtCbkType : name = address("partition"); break;
  default: name = address("BOGUS"); return 1;
  }
  fprintf(fout, "  %s extension %s\n", name, c);
  return 0;
}

int extension(defrCallbackType_e c, const char* extsn, defiUserData ud) {
  checkType(c);
  if (ud != userData) dataError();
  fprintf(fout, "BEGINEXT %s\n", extsn);
  return 0;
}

void* mallocCB(size_t size) {
  return malloc(size);
}

void* reallocCB(void* name, size_t size) {
  return realloc(name, size);
}

void freeCB(void* name) {
  free(name);
  return;
}


BEGIN_LEFDEF_PARSER_NAMESPACE
extern long long nlines;
END_LEFDEF_PARSER_NAMESPACE
static int ccr1131444 = 0;

void lineNumberCB(long long lineNo) {

    // The CCR 1131444 tests ability of the DEF parser to count 
    // input line numbers out of 32-bit int range. On the first callback 
    // call 10G lines will be added to line counter. It should be 
    // reflected in output.
    if (ccr1131444) {
        lineNo += 10000000000LL;
        defrSetNLines(lineNo);
        ccr1131444 = 0;
    }

#ifdef _WIN32
  // fprintf(fout, "Parsed %I64d number of lines!!\n", lineNo);
#else 
  // fprintf(fout, "Parsed %lld number of lines!!\n", lineNo);
#endif
}

int unUsedCB(defrCallbackType_e, void*, defiUserData) {
  fprintf(fout, "This callback is not used.\n");
  return 0;
}

void printWarning(const char *str)
{
    fprintf(stderr, "%s\n", str);
}

namespace {

void registerWriterCallbacks(io::Writer* writer) {
  defrSetWarningLogFunction(printWarning);

  defrSetUserData(writer);
  defrSetDesignCbk(dname);
  defrSetTechnologyCbk(tname);
  defrSetExtensionCbk(extension);
  defrSetDesignEndCbk(done);
  defrSetPropDefStartCbk(propstart);
  defrSetPropCbk(prop);
  defrSetPropDefEndCbk(propend);
  defrSetNetCbk(netf);
  defrSetNetNameCbk(netNamef);
  defrSetNetNonDefaultRuleCbk(nondefRulef);
  defrSetNetSubnetNameCbk(subnetNamef);
  defrSetNetPartialPathCbk(netpath);
  defrSetSNetCbk(snetf);
  defrSetComponentMaskShiftLayerCbk(compMSL);
  defrSetComponentCbk(compf);
  defrSetAddPathToNet();
  defrSetHistoryCbk(hist);
  defrSetConstraintCbk(constraint);
  defrSetAssertionCbk(constraint);
  defrSetArrayNameCbk(an);
  defrSetFloorPlanNameCbk(fn);
  defrSetDividerCbk(dn);
  defrSetBusBitCbk(bbn);
  defrSetNonDefaultCbk(ndr);

  defrSetAssertionsStartCbk(constraintst);
  defrSetConstraintsStartCbk(constraintst);
  defrSetComponentStartCbk(cs);
  defrSetPinPropStartCbk(cs);
  defrSetNetStartCbk(cs);
  defrSetStartPinsCbk(cs);
  defrSetViaStartCbk(cs);
  defrSetRegionStartCbk(cs);
  defrSetSNetStartCbk(cs);
  defrSetGroupsStartCbk(cs);
  defrSetScanchainsStartCbk(cs);
  defrSetIOTimingsStartCbk(cs);
  defrSetFPCStartCbk(cs);
  defrSetTimingDisablesStartCbk(cs);
  defrSetPartitionsStartCbk(cs);
  defrSetBlockageStartCbk(cs);
  defrSetSlotStartCbk(cs);
  defrSetFillStartCbk(cs);
  defrSetNonDefaultStartCbk(cs);
  defrSetStylesStartCbk(cs);

  defrSetNetExtCbk(ext);
  defrSetComponentExtCbk(ext);
  defrSetPinExtCbk(ext);
  defrSetViaExtCbk(ext);
  defrSetNetConnectionExtCbk(ext);
  defrSetGroupExtCbk(ext);
  defrSetScanChainExtCbk(ext);
  defrSetIoTimingsExtCbk(ext);
  defrSetPartitionsExtCbk(ext);

  defrSetUnitsCbk(unitsFn);
  defrSetVersionStrCbk(versStr);
  defrSetCaseSensitiveCbk(casesens);

  defrSetSiteCbk((defrSiteCbkFnType)cls);
  defrSetCanplaceCbk((defrSiteCbkFnType)cls);
  defrSetCannotOccupyCbk((defrSiteCbkFnType)cls);
  defrSetDieAreaCbk((defrBoxCbkFnType)cls);
  defrSetPinCapCbk((defrPinCapCbkFnType)cls);
  defrSetPinCbk((defrPinCbkFnType)cls);
  defrSetPinPropCbk((defrPinPropCbkFnType)cls);
  defrSetDefaultCapCbk((defrIntegerCbkFnType)cls);
  defrSetRowCbk((defrRowCbkFnType)cls);
  defrSetTrackCbk((defrTrackCbkFnType)cls);
  defrSetGcellGridCbk((defrGcellGridCbkFnType)cls);
  defrSetViaCbk((defrViaCbkFnType)cls);
  defrSetRegionCbk((defrRegionCbkFnType)cls);
  defrSetGroupNameCbk((defrStringCbkFnType)cls);
  defrSetGroupMemberCbk((defrStringCbkFnType)cls);
  defrSetGroupCbk((defrGroupCbkFnType)cls);
  defrSetScanchainCbk((defrScanchainCbkFnType)cls);
  defrSetIOTimingCbk((defrIOTimingCbkFnType)cls);
  defrSetFPCCbk((defrFPCCbkFnType)cls);
  defrSetTimingDisableCbk((defrTimingDisableCbkFnType)cls);
  defrSetPartitionCbk((defrPartitionCbkFnType)cls);
  defrSetBlockageCbk((defrBlockageCbkFnType)cls);
  defrSetSlotCbk((defrSlotCbkFnType)cls);
  defrSetFillCbk((defrFillCbkFnType)cls);
  defrSetStylesCbk((defrStylesCbkFnType)cls);

  defrSetAssertionsEndCbk(endfunc);
  defrSetComponentEndCbk(endfunc);
  defrSetConstraintsEndCbk(endfunc);
  defrSetNetEndCbk(endfunc);
  defrSetFPCEndCbk(endfunc);
  defrSetGroupsEndCbk(endfunc);
  defrSetIOTimingsEndCbk(endfunc);
  defrSetPartitionsEndCbk(endfunc);
  defrSetRegionEndCbk(endfunc);
  defrSetSNetEndCbk(endfunc);
  defrSetScanchainsEndCbk(endfunc);
  defrSetPinEndCbk(endfunc);
  defrSetTimingDisablesEndCbk(endfunc);
  defrSetViaEndCbk(endfunc);
  defrSetPinPropEndCbk(endfunc);
  defrSetBlockageEndCbk(endfunc);
  defrSetSlotEndCbk(endfunc);
  defrSetFillEndCbk(endfunc);
  defrSetNonDefaultEndCbk(endfunc);
  defrSetStylesEndCbk(endfunc);

  defrSetMallocFunction(mallocCB);
  defrSetReallocFunction(reallocCB);
  defrSetFreeFunction(freeCB);

  defrSetAssertionWarnings(3);
  defrSetBlockageWarnings(3);
  defrSetCaseSensitiveWarnings(3);
  defrSetComponentWarnings(3);
  defrSetConstraintWarnings(0);
  defrSetDefaultCapWarnings(3);
  defrSetGcellGridWarnings(3);
  defrSetIOTimingWarnings(3);
  defrSetNetWarnings(3);
  defrSetNonDefaultWarnings(3);
  defrSetPinExtWarnings(3);
  defrSetPinWarnings(3);
  defrSetRegionWarnings(3);
  defrSetRowWarnings(3);
  defrSetScanchainWarnings(3);
  defrSetSNetWarnings(3);
  defrSetStylesWarnings(3);
  defrSetTrackWarnings(3);
  defrSetUnitsWarnings(3);
  defrSetVersionWarnings(3);
  defrSetViaWarnings(3);
  defrSetLongLineNumberFunction(lineNumberCB);
  defrSetDeltaNumberLines(50);
  defrSetOpenLogFileAppend();
}

// The vendored reader has one callback table. Each synchronous write owns
// its session and borrows the writer and output stream for the callbacks.
class WriterSession {
 public:
  WriterSession(io::Writer* writer, FILE* output) {
    if (defrInitSession(1) != 0) {
      throw std::runtime_error("Cannot initialize DEF writer session");
    }
    userData = writer;
    fout = output;
  }

  ~WriterSession() {
    defrClear();
    userData = nullptr;
    fout = nullptr;
  }
  WriterSession(const WriterSession&) = delete;
  WriterSession& operator=(const WriterSession&) = delete;
};

// An in-place write must finish reading the old DEF before publishing the
// replacement. A sibling scratch file also keeps the input on a parser error.
class DefDestination {
 public:
  DefDestination(const std::string& path, const std::string& original, FILE* source)
      : target(path) {
    struct stat inputInfo{}, outputInfo{};
    const auto sameInode = [&] {
      return inputInfo.st_dev == outputInfo.st_dev && inputInfo.st_ino == outputInfo.st_ino;
    };
    // A preceding TA write may already have replaced the original name.
    // DR still reads from the pinned stream in that case.
    const bool aliasesInput = stat(path.c_str(), &outputInfo) == 0 && S_ISREG(outputInfo.st_mode) &&
        ((fstat(fileno(source), &inputInfo) == 0 && sameInode()) ||
         (stat(original.c_str(), &inputInfo) == 0 && sameInode()));
    if (!aliasesInput) {
      file.reset(std::fopen(path.c_str(), "w"));
    } else {
      // Follow a symlink just as fopen would. Distinct hard-link names stay
      // distinct destinations when the completed file is renamed.
      std::unique_ptr<char, decltype(&std::free)> resolved(realpath(path.c_str(), nullptr), &std::free);
      if (!resolved || access(path.c_str(), W_OK) != 0) {
        throw std::system_error(errno, std::generic_category(), "Cannot replace DEF " + path);
      }
      target = resolved.get();
      std::string name = target.substr(0, target.rfind('/') + 1) + ".tritonroute-def-XXXXXX";
      int fd = mkstemp(name.data());
      if (fd < 0) {
        throw std::system_error(errno, std::generic_category(), "Cannot stage DEF " + path);
      }
      file.reset(fdopen(fd, "w"));
      if (!file) {
        const int error = errno;
        close(fd);
        std::remove(name.c_str());
        throw std::system_error(error, std::generic_category(), "Cannot open staged DEF " + path);
      }
      permissions = inputInfo.st_mode & 0777;
      staged.swap(name);
    }
    if (!file) {
      throw std::system_error(errno, std::generic_category(), "Cannot write DEF " + path);
    }
  }

  ~DefDestination() {
    if (!staged.empty()) {
      std::remove(staged.c_str());
    }
  }
  FILE* stream() const { return file.get(); }

  void finish() {
    if (!staged.empty() && fchmod(fileno(file.get()), permissions) != 0) {
      throw std::system_error(errno, std::generic_category(), "Cannot set DEF permissions " + target);
    }
    const bool writeFailed = std::ferror(file.get());
    if (std::fclose(file.release()) != 0 || writeFailed) {
      throw std::runtime_error("Failed to write complete DEF " + target);
    }
    if (!staged.empty()) {
      if (std::rename(staged.c_str(), target.c_str()) != 0) {
        throw std::system_error(errno, std::generic_category(), "Cannot replace DEF " + target);
      }
      staged.clear();
    }
  }

 private:
  std::string target;
  std::string staged;
  mode_t permissions = 0;
  io::FileHandle file;
};

} // namespace

void io::Writer::writeDef(ReferenceDef& reference, const std::string& outputPath) {
  FILE* source = reference.read();
  DefDestination output(outputPath, reference.original(), source);
  {
    WriterSession session(this, output.stream());
    registerWriterCallbacks(this);
    if (defrRead(source, reference.name().c_str(), this, 1) != 0 || std::ferror(source)) {
      throw std::runtime_error("Failed to read complete DEF " + reference.name());
    }
    defrPrintUnusedCallbacks(output.stream());
  }
  output.finish();
}

#pragma GCC diagnostic pop
