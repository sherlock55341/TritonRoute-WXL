#ifndef TRITONROUTE_DEFW_INTERNAL_H
#define TRITONROUTE_DEFW_INTERNAL_H

#include "defrReader.hpp"
#include "defiAlias.hpp"
#include <stdio.h>
#include "io/io.h"

extern FILE* fout;
extern fr::io::Writer* userData;
extern int numObjs;
extern int isSumSet;
extern int isProp;
extern int begOperand;
extern int testDebugPrint;
extern int ignoreViaNames;
extern int ignoreRowNames;
extern double curVer;

void dataError();
void checkType(defrCallbackType_e c);
char* orientStr(int orient);
int cls(defrCallbackType_e c, void* cl, defiUserData ud);
int compMSL(defrCallbackType_e c, defiComponentMaskShiftLayer* layer,
            defiUserData ud);
int netpath(defrCallbackType_e c, defiNet* net, defiUserData ud);
int netNamef(defrCallbackType_e c, const char* name, defiUserData ud);
int subnetNamef(defrCallbackType_e c, const char* name, defiUserData ud);
int nondefRulef(defrCallbackType_e c, const char* name, defiUserData ud);
int netf(defrCallbackType_e c, defiNet* net, defiUserData ud);
int snetpath(defrCallbackType_e c, defiNet* net, defiUserData ud);
int snetwire(defrCallbackType_e c, defiNet* net, defiUserData ud);
int snetf(defrCallbackType_e c, defiNet* net, defiUserData ud);

#endif
