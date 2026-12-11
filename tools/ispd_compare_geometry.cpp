// Emit canonical route paths and a design inventory using the vendored DEF reader.
#include <algorithm>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "defrReader.hpp"

namespace {
using namespace LefDefParser;

auto quoted(const char* value) {
  return std::quoted(value ? value : "");
}

struct State {
  bool complete = false;
  bool trailingData = false;
  std::vector<std::string> blockages;
  std::vector<std::string> tracks;
  std::vector<std::string> grids;
};

struct CloseFile {
  void operator()(FILE* file) const { std::fclose(file); }
};

void beginRecord(const char* kind, const char* name) {
  std::cout << kind << ' ' << quoted(name) << '\t';
}

void appendSorted(std::vector<std::string>& items) {
  std::sort(items.begin(), items.end());
  for (const auto& item : items)
    std::cout << ' ' << std::quoted(item);
  std::cout << '\n';
}

std::string routePath(const defiWire& wire, const defiPath& path) {
  std::ostringstream fields;
  fields << wire.wireType() << ' ' << quoted(wire.wireShieldNetName());
  std::vector<std::string> points;
  bool simpleLine = true;
  path.initTraverse();
  for (int kind = path.next(); kind != DEFIPATH_DONE; kind = path.next()) {
    int x = 0, y = 0, a = 0, b = 0;
    std::ostringstream point;
    if (!points.empty() && kind != DEFIPATH_POINT && kind != DEFIPATH_FLUSHPOINT) {
      for (const auto& pending : points) fields << pending;
      points.clear();
      simpleLine = false;
    }
    switch (kind) {
      case DEFIPATH_LAYER: fields << " LAYER " << quoted(path.getLayer()); break;
      case DEFIPATH_VIA: fields << " VIA " << quoted(path.getVia()); break;
      case DEFIPATH_VIAROTATION: fields << " ORIENT " << path.getViaRotation(); break;
      case DEFIPATH_WIDTH: fields << " WIDTH " << path.getWidth(); break;
      case DEFIPATH_TAPER: fields << " TAPER"; break;
      case DEFIPATH_SHAPE: fields << " SHAPE " << quoted(path.getShape()); break;
      case DEFIPATH_STYLE: fields << " STYLE " << path.getStyle(); break;
      case DEFIPATH_TAPERRULE: fields << " TAPERRULE " << quoted(path.getTaperRule()); break;
      case DEFIPATH_MASK:
        fields << " MASK " << path.getMask();
        simpleLine = false;
        break;
      case DEFIPATH_POINT:
      case DEFIPATH_FLUSHPOINT:
        if (kind == DEFIPATH_POINT) {
          path.getPoint(&x, &y);
          point << " POINT " << x << ' ' << y;
        } else {
          path.getFlushPoint(&x, &y, &a);
          point << " FLUSH " << x << ' ' << y << ' ' << a;
        }
        if (simpleLine) points.push_back(point.str());
        else fields << point.str();
        break;
      case DEFIPATH_VIRTUALPOINT:
        path.getVirtualPoint(&x, &y);
        fields << " VIRTUAL " << x << ' ' << y;
        break;
      case DEFIPATH_RECT:
        path.getViaRect(&x, &y, &a, &b);
        fields << " RECT " << x << ' ' << y << ' ' << a << ' ' << b;
        break;
      case DEFIPATH_VIAMASK:
        fields << " VIAMASK " << path.getViaTopMask() << ' ' << path.getViaCutMask()
               << ' ' << path.getViaBottomMask();
        break;
      case DEFIPATH_VIADATA:
        path.getViaData(&x, &y, &a, &b);
        fields << " VIAARRAY " << x << ' ' << y << ' ' << a << ' ' << b;
        break;
      default:
        return {};
    }
  }
  if (simpleLine && points.size() == 2 && points[1] < points[0])
    std::swap(points[0], points[1]);
  for (const auto& point : points) fields << point;
  return fields.str();
}

void appendPoints(std::ostringstream& fields, defiPoints points) {
  for (int i = 0; i < points.numPoints; ++i)
    fields << ' ' << points.x[i] << ' ' << points.y[i];
}

int netRecord(defrCallbackType_e type, defiNet* net, defiUserData) {
  const bool special = type == defrSNetCbkType;
  const int connections = net->numConnections();
  std::vector<std::string> inventory;
  inventory.reserve(connections + 1);
  if (net->hasNonDefaultRule()) {
    std::ostringstream rule;
    rule << "NONDEFAULTRULE " << quoted(net->nonDefaultRule());
    inventory.push_back(rule.str());
  }
  for (int i = 0; i < connections; ++i) {
    std::ostringstream terminal;
    terminal << quoted(net->instance(i)) << ' ' << quoted(net->pin(i)) << ' '
             << net->pinIsMustJoin(i) << ' ' << net->pinIsSynthesized(i);
    inventory.push_back(terminal.str());
  }
  beginRecord(special ? "SPECIAL_CONNECTIONS" : "CONNECTIONS", net->name());
  appendSorted(inventory);

  if (net->numSubnets() || net->numShields() || net->numNoShields() || net->numPaths()) {
    std::cerr << "Unsupported legacy or subnet routing on " << net->name() << '\n';
    return 1;
  }
  std::vector<std::string> routed;
  std::vector<std::string> fixed;
  for (int i = 0; i < net->numWires(); ++i) {
    const auto& wire = *net->wire(i);
    const std::string typeName = wire.wireType();
    auto& paths = !special && typeName == "ROUTED" ? routed : fixed;
    for (int j = 0; j < wire.numPaths(); ++j) {
      auto route = routePath(wire, *wire.path(j));
      if (route.empty()) return 1;
      paths.push_back(std::move(route));
    }
  }
  for (int i = 0; i < net->numRectangles(); ++i) {
    std::ostringstream rect;
    rect << "RECT " << quoted(net->rectName(i)) << ' ' << net->xl(i) << ' '
         << net->yl(i) << ' ' << net->xh(i) << ' ' << net->yh(i) << ' ' << net->rectMask(i)
         << ' ' << quoted(net->rectRouteStatus(i)) << ' ' << quoted(net->rectRouteStatusShieldName(i))
         << ' ' << quoted(net->rectShapeType(i));
    fixed.push_back(rect.str());
  }
  for (int i = 0; i < net->numPolygons(); ++i) {
    std::ostringstream poly;
    poly << "POLYGON " << quoted(net->polygonName(i)) << ' ' << net->polyMask(i)
         << ' ' << quoted(net->polyRouteStatus(i)) << ' ' << quoted(net->polyRouteStatusShieldName(i))
         << ' ' << quoted(net->polyShapeType(i));
    appendPoints(poly, net->getPolygon(i));
    fixed.push_back(poly.str());
  }
  for (int i = 0; i < net->numViaSpecs(); ++i) {
    std::ostringstream via;
    via << "VIA " << quoted(net->viaName(i)) << ' ' << net->viaOrient(i)
        << ' ' << net->topMaskNum(i) << ' ' << net->cutMaskNum(i) << ' ' << net->bottomMaskNum(i)
        << ' ' << quoted(net->viaRouteStatus(i)) << ' ' << quoted(net->viaRouteStatusShieldName(i))
        << ' ' << quoted(net->viaShapeType(i));
    appendPoints(via, net->getViaPts(i));
    fixed.push_back(via.str());
  }
  beginRecord(special ? "SPECIAL_ROUTES" : "FIXED_ROUTES", net->name());
  appendSorted(fixed);
  if (!special) {
    beginRecord("ROUTED", net->name());
    appendSorted(routed);
  }
  return std::cout ? 0 : 1;
}

int componentRecord(defrCallbackType_e, defiComponent* comp, defiUserData) {
  beginRecord("COMPONENT", comp->id());
  std::cout << quoted(comp->name()) << ' ' << comp->placementStatus();
  if (!comp->isUnplaced())
    std::cout << ' ' << comp->placementX() << ' ' << comp->placementY()
              << ' ' << comp->placementOrient();
  std::cout << '\n';
  return 0;
}

template <typename Pin>
void appendPinPlacement(std::ostringstream& fields, const Pin& pin) {
  fields << pin.hasPlacement();
  if (pin.hasPlacement())
    fields << ' ' << pin.isPlaced() << ' ' << pin.isFixed() << ' ' << pin.isCover()
           << ' ' << pin.placementX() << ' ' << pin.placementY() << ' ' << pin.orient();
}

template <typename Pin>
void appendPinShapes(std::vector<std::string>& shapes, const Pin& pin) {
  for (int i = 0; i < pin.numLayer(); ++i) {
    int xl, yl, xh, yh;
    pin.bounds(i, &xl, &yl, &xh, &yh);
    std::ostringstream rect;
    rect << "RECT " << quoted(pin.layer(i)) << ' ' << xl << ' ' << yl << ' ' << xh << ' '
         << yh << ' ' << pin.layerMask(i);
    if (pin.hasLayerSpacing(i)) rect << " SPACING " << pin.layerSpacing(i);
    if (pin.hasLayerDesignRuleWidth(i)) rect << " WIDTH " << pin.layerDesignRuleWidth(i);
    shapes.push_back(rect.str());
  }
  for (int i = 0; i < pin.numPolygons(); ++i) {
    std::ostringstream poly;
    poly << "POLYGON " << quoted(pin.polygonName(i)) << ' ' << pin.polygonMask(i);
    if (pin.hasPolygonSpacing(i)) poly << " SPACING " << pin.polygonSpacing(i);
    if (pin.hasPolygonDesignRuleWidth(i)) poly << " WIDTH " << pin.polygonDesignRuleWidth(i);
    appendPoints(poly, pin.getPolygon(i));
    shapes.push_back(poly.str());
  }
  for (int i = 0; i < pin.numVias(); ++i) {
    std::ostringstream via;
    via << "VIA " << quoted(pin.viaName(i)) << ' ' << pin.viaPtX(i) << ' ' << pin.viaPtY(i)
        << ' ' << pin.viaTopMask(i) << ' ' << pin.viaCutMask(i) << ' ' << pin.viaBottomMask(i);
    shapes.push_back(via.str());
  }
}

int pinRecord(defrCallbackType_e, defiPin* pin, defiUserData) {
  std::ostringstream fields;
  fields << "PIN " << quoted(pin->netName()) << ' ' << pin->hasSpecial() << ' '
         << pin->isUnplaced() << ' ';
  if (pin->hasDirection()) fields << "DIRECTION " << quoted(pin->direction()) << ' ';
  if (pin->hasUse()) fields << "USE " << quoted(pin->use()) << ' ';
  appendPinPlacement(fields, *pin);

  std::vector<std::string> shapes{fields.str()};
  appendPinShapes(shapes, *pin);
  for (int i = 0; i < pin->numPorts(); ++i) {
    const auto& port = *pin->pinPort(i);
    std::vector<std::string> portShapes;
    appendPinShapes(portShapes, port);
    std::sort(portShapes.begin(), portShapes.end());
    std::ostringstream portFields;
    portFields << "PORT ";
    appendPinPlacement(portFields, port);
    for (const auto& shape : portShapes) portFields << ' ' << std::quoted(shape);
    shapes.push_back(portFields.str());
  }
  beginRecord("PIN", pin->pinName());
  appendSorted(shapes);
  return 0;
}

int viaRecord(defrCallbackType_e, defiVia* via, defiUserData) {
  std::vector<std::string> shapes;
  for (int i = 0; i < via->numLayers(); ++i) {
    int xl, yl, xh, yh;
    char* layer;
    via->layer(i, &layer, &xl, &yl, &xh, &yh);
    std::ostringstream fields;
    fields << "RECT " << quoted(layer) << ' ' << xl << ' ' << yl << ' ' << xh << ' ' << yh;
    if (via->hasRectMask(i)) fields << " MASK " << via->rectMask(i);
    shapes.push_back(fields.str());
  }
  for (int i = 0; i < via->numPolygons(); ++i) {
    std::ostringstream poly;
    poly << "POLYGON " << quoted(via->polygonName(i));
    if (via->hasPolyMask(i)) poly << " MASK " << via->polyMask(i);
    appendPoints(poly, via->getPolygon(i));
    shapes.push_back(poly.str());
  }
  if (via->hasViaRule()) {
    char *rule, *bottom, *cut, *top;
    int x, y, dx, dy, bx, by, tx, ty;
    via->viaRule(&rule, &x, &y, &bottom, &cut, &top, &dx, &dy, &bx, &by, &tx, &ty);
    std::ostringstream fields;
    fields << "RULE " << quoted(rule) << ' ' << quoted(bottom) << ' ' << quoted(cut) << ' '
           << quoted(top) << ' ' << x << ' ' << y << ' ' << dx << ' ' << dy
           << ' ' << bx << ' ' << by << ' ' << tx << ' ' << ty;
    if (via->hasRowCol()) {
      via->rowCol(&x, &y);
      fields << " ROWCOL " << x << ' ' << y;
    }
    if (via->hasOrigin()) {
      via->origin(&x, &y);
      fields << " ORIGIN " << x << ' ' << y;
    }
    if (via->hasOffset()) {
      via->offset(&bx, &by, &tx, &ty);
      fields << " OFFSET " << bx << ' ' << by << ' ' << tx << ' ' << ty;
    }
    if (via->hasCutPattern()) fields << " CUTPATTERN " << quoted(via->cutPattern());
    shapes.push_back(fields.str());
  }
  if (via->hasPattern()) {
    std::ostringstream pattern;
    pattern << "PATTERN " << quoted(via->pattern());
    shapes.push_back(pattern.str());
  }
  beginRecord("VIA", via->name());
  appendSorted(shapes);
  return 0;
}

int rowRecord(defrCallbackType_e, defiRow* row, defiUserData) {
  std::vector<std::string> properties;
  std::ostringstream location;
  location << quoted(row->macro()) << ' ' << std::setprecision(17) << row->x() << ' '
           << row->y() << ' ' << row->orient();
  if (row->hasDo()) location << " DO " << row->xNum() << ' ' << row->yNum();
  if (row->hasDoStep()) location << " STEP " << row->xStep() << ' ' << row->yStep();
  properties.push_back(location.str());
  for (int i = 0; i < row->numProps(); ++i) {
    std::ostringstream prop;
    prop << "PROPERTY " << quoted(row->propName(i)) << ' ' << row->propType(i);
    if (row->propIsNumber(i)) prop << ' ' << std::setprecision(17) << row->propNumber(i);
    else prop << ' ' << quoted(row->propValue(i));
    properties.push_back(prop.str());
  }
  beginRecord("ROW", row->name());
  appendSorted(properties);
  return 0;
}

int trackRecord(defrCallbackType_e, defiTrack* track, defiUserData data) {
  std::ostringstream fields;
  fields << quoted(track->macro()) << ' ' << std::setprecision(17) << track->x() << ' '
         << track->xNum() << ' ' << track->xStep() << ' ' << track->firstTrackMask()
         << ' ' << track->sameMask();
  std::vector<std::string> layers;
  for (int i = 0; i < track->numLayers(); ++i)
    layers.emplace_back(track->layer(i));
  std::sort(layers.begin(), layers.end());
  for (const auto& layer : layers) fields << ' ' << std::quoted(layer);
  static_cast<State*>(data)->tracks.push_back(fields.str());
  return 0;
}

int gridRecord(defrCallbackType_e, defiGcellGrid* grid, defiUserData data) {
  std::ostringstream fields;
  fields << quoted(grid->macro()) << ' ' << grid->x() << ' ' << grid->xNum() << ' '
         << std::setprecision(17) << grid->xStep();
  static_cast<State*>(data)->grids.push_back(fields.str());
  return 0;
}

void diagnostic(defiUserData data, const char* message) {
  if (std::string_view(message).find("INFO (DEFPARS-8000):") == 0)
    static_cast<State*>(data)->trailingData = true;
  std::fputs(message, stderr);
}

int nonDefaultRecord(defrCallbackType_e, defiNonDefault* rule, defiUserData) {
  std::vector<std::string> properties;
  if (rule->hasHardspacing()) properties.push_back("HARDSPACING");
  for (int i = 0; i < rule->numLayers(); ++i) {
    std::ostringstream layer;
    layer << "LAYER " << quoted(rule->layerName(i)) << " WIDTH " << rule->layerWidthVal(i);
    if (rule->hasLayerDiagWidth(i)) layer << " DIAGWIDTH " << rule->layerDiagWidthVal(i);
    if (rule->hasLayerSpacing(i)) layer << " SPACING " << rule->layerSpacingVal(i);
    if (rule->hasLayerWireExt(i)) layer << " WIREEXT " << rule->layerWireExtVal(i);
    properties.push_back(layer.str());
  }
  for (int i = 0; i < rule->numVias(); ++i)
    properties.push_back(std::string("VIA ") + rule->viaName(i));
  for (int i = 0; i < rule->numViaRules(); ++i)
    properties.push_back(std::string("VIARULE ") + rule->viaRuleName(i));
  for (int i = 0; i < rule->numMinCuts(); ++i) {
    std::ostringstream cuts;
    cuts << "MINCUTS " << quoted(rule->cutLayerName(i)) << ' ' << rule->numCuts(i);
    properties.push_back(cuts.str());
  }
  for (int i = 0; i < rule->numProps(); ++i) {
    std::ostringstream prop;
    prop << "PROPERTY " << quoted(rule->propName(i)) << ' ' << rule->propType(i);
    if (rule->propIsNumber(i)) prop << ' ' << std::setprecision(17) << rule->propNumber(i);
    else prop << ' ' << quoted(rule->propValue(i));
    properties.push_back(prop.str());
  }
  beginRecord("NONDEFAULTRULE", rule->name());
  appendSorted(properties);
  return 0;
}

int blockageRecord(defrCallbackType_e, defiBlockage* blockage, defiUserData data) {
  std::ostringstream fields;
  if (blockage->hasLayer()) fields << "LAYER " << quoted(blockage->layerName());
  else fields << "PLACEMENT";
  if (blockage->hasComponent())
    fields << " COMPONENT " << quoted(blockage->hasLayer() ? blockage->layerComponentName()
                                                         : blockage->placementComponentName());
  if (blockage->hasSlots()) fields << " SLOTS";
  if (blockage->hasFills()) fields << " FILLS";
  if (blockage->hasPushdown()) fields << " PUSHDOWN";
  if (blockage->hasExceptpgnet()) fields << " EXCEPTPGNET";
  if (blockage->hasSoft()) fields << " SOFT";
  if (blockage->hasPartial())
    fields << " PARTIAL " << std::setprecision(17) << blockage->placementMaxDensity();
  if (blockage->hasSpacing()) fields << " SPACING " << blockage->minSpacing();
  if (blockage->hasDesignRuleWidth()) fields << " WIDTH " << blockage->designRuleWidth();
  if (blockage->hasMask()) fields << " MASK " << blockage->mask();

  std::vector<std::string> shapes;
  for (int i = 0; i < blockage->numRectangles(); ++i) {
    std::ostringstream rect;
    rect << "RECT " << blockage->xl(i) << ' ' << blockage->yl(i) << ' '
         << blockage->xh(i) << ' ' << blockage->yh(i);
    shapes.push_back(rect.str());
  }
  for (int i = 0; i < blockage->numPolygons(); ++i) {
    std::ostringstream polygon;
    polygon << "POLYGON";
    appendPoints(polygon, blockage->getPolygon(i));
    shapes.push_back(polygon.str());
  }
  std::sort(shapes.begin(), shapes.end());
  for (const auto& shape : shapes) fields << ' ' << std::quoted(shape);
  static_cast<State*>(data)->blockages.push_back(fields.str());
  return 0;
}

int dieRecord(defrCallbackType_e, defiBox* box, defiUserData) {
  std::ostringstream positions;
  appendPoints(positions, box->getPoint());
  beginRecord("DIEAREA", "");
  std::cout << positions.str() << '\n';
  return 0;
}

int designName(defrCallbackType_e, const char* name, defiUserData) {
  beginRecord("DESIGN", "");
  std::cout << quoted(name) << '\n';
  return 0;
}

int unitsRecord(defrCallbackType_e, double units, defiUserData) {
  beginRecord("DBU_PER_MICRON", "");
  std::cout << std::setprecision(17) << units << '\n';
  return 0;
}

int designEnd(defrCallbackType_e, void*, defiUserData data) {
  auto& state = *static_cast<State*>(data);
  beginRecord("BLOCKAGES", "");
  appendSorted(state.blockages);
  beginRecord("TRACKS", "");
  appendSorted(state.tracks);
  beginRecord("GCELLGRID", "");
  appendSorted(state.grids);
  state.complete = true;
  return 0;
}
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  std::unique_ptr<FILE, CloseFile> input(std::fopen(argv[1], "r"));
  if (!input) return 2;

  State state;
  defrInitSession(1);
  defrSetContextWarningLogFunction(diagnostic);
  defrSetDesignCbk(designName);
  defrSetRowCbk(rowRecord);
  defrSetTrackCbk(trackRecord);
  defrSetGcellGridCbk(gridRecord);
  defrSetDesignEndCbk(designEnd);
  defrSetDieAreaCbk(dieRecord);
  defrSetNonDefaultCbk(nonDefaultRecord);
  defrSetBlockageCbk(blockageRecord);
  defrSetUnitsCbk(unitsRecord);
  defrSetComponentCbk(componentRecord);
  defrSetPinCbk(pinRecord);
  defrSetViaCbk(viaRecord);
  defrSetNetCbk(netRecord);
  defrSetSNetCbk(netRecord);
  defrSetAddPathToNet();
  const int status = defrRead(input.get(), argv[1], &state, 1);
  defrClear();
  return status == 0 && state.complete && !state.trailingData && std::cout ? 0 : 1;
}
