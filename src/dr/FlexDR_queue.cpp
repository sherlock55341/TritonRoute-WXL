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
  auto decay = [](auto& history, auto decayCost) {
    for (auto it = history.begin(); it != history.end();) {
      if (decayCost(*it)) {
        it = history.erase(it);
      } else {
        ++it;
      }
    }
  };
  decay(planarHistoryMarkers, [&](const auto& index) {
    return gridGraph.decayMarkerCostPlanar(index.x(), index.y(), index.z(), MARKERDECAY);
  });
  decay(viaHistoryMarkers, [&](const auto& index) {
    return gridGraph.decayMarkerCostVia(index.x(), index.y(), index.z(), MARKERDECAY);
  });
}

void FlexDRWorker::route_queue_addMarkerCost(const vector<unique_ptr<frMarker>>& newMarkers) {
  for (const auto& marker : newMarkers) {
    if (getFixMode() < 9) {
      initMazeCost_marker_fixMode_3(*marker);
    } else {
      initMazeCost_marker_route_queue(*marker);
    }
  }
}

void FlexDRWorker::route_queue_addMarkerCost() {
  for (auto& marker : markers) {
    if (getFixMode() < 9) {
      initMazeCost_marker_fixMode_3(marker);
    } else {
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
  const auto canReroute = [this](const drNet* subnet) {
    return subnet->getNumReroutes() < getMazeEndIter();
  };

  // Consider all eligible aggressors before falling back to the marker sources.
  set<frBlockObject*> routeOwners;
  const auto considerOwner = [&](frBlockObject* owner) {
    if (!owner || owner->typeId() != frcNet) {
      return;
    }
    auto* net = static_cast<frNet*>(owner);
    if (net->getType() != frNetEnum::frcNormalNet && net->getType() != frNetEnum::frcClockNet) {
      return;
    }
    const auto* subnets = getDRNets(net);
    if (subnets && any_of(subnets->begin(), subnets->end(), canReroute)) {
      routeOwners.insert(owner);
    }
  };

  for (const auto& aggressor : marker->getAggressors()) {
    considerOwner(aggressor.first);
  }
  const auto& sources = marker->getSrcs();
  if (routeOwners.empty()) {
    for (auto* source : sources) {
      considerOwner(source);
    }
  }
  if (routeOwners.empty()) {
    return;
  }

  // Both owner sets use pointer order. Keep worker order within each owner.
  for (auto* owner : routeOwners) {
    if (!uniqueAggressors.insert(owner).second) {
      continue;
    }
    for (auto* subnet : *getDRNets(static_cast<frNet*>(owner))) {
      if (canReroute(subnet)) {
        routes.push_back({subnet, QueueAction::route, subnet->getNumReroutes()});
      }
    }
  }

  // An owner queued by an earlier marker still suppresses fallback for this one.
  for (auto* source : sources) {
    if (source && !routeOwners.count(source) && uniqueVictims.insert(source).second) {
      checks.push_back({source, QueueAction::check, -1});
    }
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
