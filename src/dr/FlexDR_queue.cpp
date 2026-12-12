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

#include "dr/FlexDR.h"
#include <algorithm>

using namespace std;
using namespace fr;

void FlexDRWorker::route_queue_resetRipup() {
  for (auto &net: nets) {
    net->resetNumReroutes();
  }
}

void FlexDRWorker::route_queue_markerCostDecay() {
  for (auto it = planarHistoryMarkers.begin(); it != planarHistoryMarkers.end();) {
    auto currIt = it;
    auto &mi = *currIt;
    ++it;
    if (gridGraph.decayMarkerCostPlanar(mi.x(), mi.y(), mi.z(), MARKERDECAY)) {
    // if (gridGraph.decayMarkerCostPlanar(mi.x(), mi.y(), mi.z())) {
      planarHistoryMarkers.erase(currIt);
    }
  }
  for (auto it = viaHistoryMarkers.begin(); it != viaHistoryMarkers.end();) {
    auto currIt = it;
    auto &mi = *currIt;
    ++it;
    if (gridGraph.decayMarkerCostVia(mi.x(), mi.y(), mi.z(), MARKERDECAY)) {
    // if (gridGraph.decayMarkerCostVia(mi.x(), mi.y(), mi.z())) {
      viaHistoryMarkers.erase(currIt);
    }
  }
}

void FlexDRWorker::route_queue_addMarkerCost(const vector<unique_ptr<frMarker> > &markers) {
  if (getFixMode() < 9) {
  // if (true) {
    for (auto &uMarker: markers) {
      auto &marker = *(uMarker.get());
      initMazeCost_marker_fixMode_3(marker);
    }
  } else {
    for (auto &uMarker: markers) {
      auto &marker = *(uMarker.get());
      initMazeCost_marker_route_queue(marker);
    }
  }
}

// init from member markers
void FlexDRWorker::route_queue_addMarkerCost() {
  if (getFixMode() < 9) {
  // if (true) {
    for (auto &marker: markers) {
      initMazeCost_marker_fixMode_3(marker);
    }
  } else {
    for (auto &marker: markers) {
      initMazeCost_marker_route_queue(marker);
    }
  }
}

void FlexDRWorker::route_queue_init_queue(deque<RerouteEntry> &rerouteQueue) {
  set<frBlockObject*> uniqueVictims;
  set<frBlockObject*> uniqueAggressors;
  vector<RerouteEntry> checks;
  vector<RerouteEntry> routes;

  if (getRipupMode() == 0) {
    for (auto &marker: markers) {
      route_queue_update_from_marker(&marker, uniqueVictims, uniqueAggressors, checks, routes);
    }
  } else if (getRipupMode() == 1 || getRipupMode() == 2) {
    // initNet omitted existing route figures for both full rip-up modes.
    vector<drNet*> ripupNets;
    for (auto &net: nets) {
      ripupNets.push_back(net.get());
    }

    mazeIterInit_sortRerouteNets(0, ripupNets);

    for (auto &net: ripupNets) {
      routes.push_back({net, QueueAction::route, 0});
      // Reserve via access for the first route attempt.
      initMazeCost_via_helper(net, true);
    }
  } else {
    cout << "Error: unsupported ripup mode\n";
  }
  route_queue_update_queue(checks, routes, rerouteQueue);
}

void FlexDRWorker::route_queue_update_queue(const vector<RerouteEntry> &checks,
                                            const vector<RerouteEntry> &routes,
                                            deque<RerouteEntry> &rerouteQueue) {
  for (auto &route: routes) {
    rerouteQueue.push_back(route);
  }
  for (auto &check: checks) {
    rerouteQueue.push_back(check);
  }
}

// uniqueVictims and uniqueAggressors track check and route owners across the entire marker batch.
void FlexDRWorker::route_queue_update_from_marker(frMarker *marker,
                                                  set<frBlockObject*> &uniqueVictims,
                                                  set<frBlockObject*> &uniqueAggressors,
                                                  vector<RerouteEntry> &checks,
                                                  vector<RerouteEntry> &routes) {
  vector<frBlockObject*> newCheckOwners;
  vector<frBlockObject*> newRouteOwners;

  // Prefer normal and clock aggressors that still have a subnet eligible for rerouting.
  auto &markerAggressors = marker->getAggressors();
  set<frNet*> signalAggressorNets;
  set<frBlockObject*> routableAggressors;

  for (auto &aggressorPair: markerAggressors) {
    auto &aggressor = aggressorPair.first;
    if (aggressor && aggressor->typeId() == frcNet) {
      auto designNet = static_cast<frNet*>(aggressor);
      if (designNet->getType() == frNetEnum::frcNormalNet || designNet->getType() == frNetEnum::frcClockNet) {
        signalAggressorNets.insert(designNet);
        if (getDRNets(designNet)) {
          for (auto subnet: *(getDRNets(designNet))) {
            if (subnet->getNumReroutes() >= getMazeEndIter()) {
              continue;
            }
            routableAggressors.insert(aggressor);
          }
        }
      }
    }
  }

  bool hasRoutableSubnet = false;
  if (!signalAggressorNets.empty()) {
    for (auto &designNet: signalAggressorNets) {
      if (getDRNets(designNet)) {
        for (auto subnet: *(getDRNets(designNet))) {
          if (subnet->getNumReroutes() >= getMazeEndIter()) {
            continue;
          }
          if (uniqueAggressors.find(designNet) == uniqueAggressors.end()) {
            uniqueAggressors.insert(designNet);
            newRouteOwners.push_back(designNet);
          }
          hasRoutableSubnet = true;
        }
      }
    }
  }

  // A previously queued aggressor can still require checks on the other owners.
  if (hasRoutableSubnet) {
    set<frBlockObject*> ownersToCheck;
    for (auto &src: marker->getSrcs()) {
      if (routableAggressors.find(src) == routableAggressors.end()) {
        if (src) {
          ownersToCheck.insert(src);
        }
      }
    }
    for (auto &owner: ownersToCheck) {
      if (uniqueVictims.find(owner) == uniqueVictims.end()) {
        uniqueVictims.insert(owner);
        newCheckOwners.push_back(owner);
      }
    }
  } else {
    // Without an eligible aggressor, try the owners listed as marker sources.
    set<frBlockObject*> owners, fallbackOwners, routableSources;
    auto &srcs = marker->getSrcs();
    for (auto &src: srcs) {
      if (src) {
        owners.insert(src);
      }
    }
    std::set_difference(owners.begin(), owners.end(),
                        routableAggressors.begin(), routableAggressors.end(),
                        std::inserter(fallbackOwners, fallbackOwners.end()));
    for (auto &owner: fallbackOwners) {
      if (owner && owner->typeId() == frcNet) {
        auto designNet = static_cast<frNet*>(owner);
        if (designNet->getType() == frNetEnum::frcNormalNet || designNet->getType() == frNetEnum::frcClockNet) {
          if (getDRNets(designNet)) {
            for (auto subnet: *(getDRNets(designNet))) {
              if (subnet->getNumReroutes() >= getMazeEndIter()) {
                continue;
              }
              if (uniqueAggressors.find(designNet) == uniqueAggressors.end()) {
                uniqueAggressors.insert(designNet);
                newRouteOwners.push_back(designNet);
              }
              routableSources.insert(owner);
              hasRoutableSubnet = true;
            }
          }
        }
      }
    }
    if (hasRoutableSubnet) {
      set<frBlockObject*> ownersToCheck;
      for (auto &src: marker->getSrcs()) {
        if (routableSources.find(src) == routableSources.end()) {
          if (src) {
            ownersToCheck.insert(src);
          }
        }
      }
      for (auto &owner: ownersToCheck) {
        if (uniqueVictims.find(owner) == uniqueVictims.end()) {
          uniqueVictims.insert(owner);
          newCheckOwners.push_back(owner);
        }
      }
    }
  }

  // The pointer-ordered sets determine owner order. Emit subnets of each owner in worker order.
  for (auto &routeOwner: newRouteOwners) {
    if (routeOwner && routeOwner->typeId() == frcNet) {
      auto designNet = static_cast<frNet*>(routeOwner);
      if (designNet->getType() == frNetEnum::frcNormalNet || designNet->getType() == frNetEnum::frcClockNet) {
        if (getDRNets(designNet)) {
          for (auto subnet: *(getDRNets(designNet))) {
            if (subnet->getNumReroutes() >= getMazeEndIter()) {
              continue;
            }
            routes.push_back({subnet, QueueAction::route, subnet->getNumReroutes()});
          }
        }
      }
    }
  }

  for (auto &checkOwner: newCheckOwners) {
    checks.push_back({checkOwner, QueueAction::check, -1});
  }
}

void FlexDRWorker::route_queue_update_queue(const vector<unique_ptr<frMarker> > &markers,
                                            deque<RerouteEntry> &rerouteQueue) {
  set<frBlockObject*> uniqueVictims;
  set<frBlockObject*> uniqueAggressors;
  vector<RerouteEntry> checks;
  vector<RerouteEntry> routes;

  for (auto &uMarker: markers) {
    auto marker = uMarker.get();
    route_queue_update_from_marker(marker, uniqueVictims, uniqueAggressors, checks, routes);
  }

  route_queue_update_queue(checks, routes, rerouteQueue);
}

// void FlexDRWorker::init_snr_iter() {
//   mazeIterInit_snr_resetRipup();
//   initMazeCost_marker_snr();
// }

// void FlexDRWorker::mazeIterInit_snr_resetRipup() {
//   if (getFixMode() == 9) {
//     for (auto &net: nets) {
//       net->resetNumReroutes();
//     }
//   }
// }

// void FlexDRWorker::initMazeCost_marker_snr() {
//   for (auto it = planarHistoryMarkers.begin(); it != planarHistoryMarkers.end();) {
//     auto currIt = it;
//     auto &mi = *currIt;
//     ++it;
//     if (gridGraph.decayMarkerCostPlanar(mi.x(), mi.y(), mi.z(), MARKERDECAY)) {
//       planarHistoryMarkers.erase(currIt);
//     }
//   }
//   for (auto it = viaHistoryMarkers.begin(); it != viaHistoryMarkers.end();) {
//     auto currIt = it;
//     auto &mi = *currIt;
//     ++it;
//     if (gridGraph.decayMarkerCostVia(mi.x(), mi.y(), mi.z(), MARKERDECAY)) {
//       viaHistoryMarkers.erase(currIt);
//     }
//   }

//   if (getFixMode() == 9) {
//     for (auto &marker: markers) {
//       initMazeCost_marker_fixMode_9(marker);
//     }
//   }
// }

// void FlexDRWorker::initMazeCost_marker_fixMode_9(const frMarker &marker) {
//   bool fixable = false;
//   fixable = initMazeCost_marker_fixMode_9_addHistoryCost(marker, true);
//   if (!fixable) {
//     return;
//   }
// }

// bool FlexDRWorker::initMazeCost_marker_fixMode_9_addHistoryCost(const frMarker &marker, bool isAddCost) {
//   bool enableOutput = false;
//   //bool enableOutput = true;

//   frBox mBox, bloatBox;
//   FlexMazeIdx mIdx1, mIdx2;

//   marker.getBBox(mBox);
//   auto lNum   = marker.getLayerNum();
//   auto topLNum = getDesign()->getTech()->getTopLayerNum();
//   frCoord width;
//   frMIdx zIdx;
//   if (getDesign()->getTech()->getLayer(lNum)->getType() == frLayerTypeEnum::CUT) {
//     width = getDesign()->getTech()->getLayer(lNum - 1)->getWidth();
//     zIdx = gridGraph.getMazeZIdx(lNum - 1);
//   } else {
//     width = getDesign()->getTech()->getLayer(lNum)->getWidth();
//     zIdx = gridGraph.getMazeZIdx(lNum);
//   }
//   mBox.bloat(width * workerMarkerBloatWidth, bloatBox);
//   gridGraph.getIdxBox(mIdx1, mIdx2, bloatBox);

//   frMIdx minZIdx = max(0, int(zIdx - workerMarkerBloatDepth / 2));
//   frMIdx maxZIdx;
//   if (getDesign()->getTech()->getLayer(topLNum)->getType() == frLayerTypeEnum::CUT) {
//     maxZIdx = gridGraph.getMazeZIdx(topLNum- 1);
//   } else {
//     maxZIdx = gridGraph.getMazeZIdx(topLNum);
//   }
//   maxZIdx = min(int(maxZIdx), int(zIdx + workerMarkerBloatDepth / 2));

//   for (int k = minZIdx; k <= maxZIdx; k++) {
//     for (int i = mIdx1.x(); i <= mIdx2.x(); i++) {
//       for (int j = mIdx1.y(); j <= mIdx2.y(); j++) {
//         gridGraph.addMarkerCostPlanar(i, j, k);
//         gridGraph.addMarkerCost(i, j, k, frDirEnum::U); // always block upper via in case stack via
//       }
//     }
//   }
//   return true;
// }
