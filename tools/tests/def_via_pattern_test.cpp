#include "frDesign.h"
#include "io/ReferenceDef.h"
#include "io/io.h"

#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
const char* timingDisables = R"(TIMINGDISABLES 4 ;
- FROMPIN A IN TOPIN B OUT ;
- THRUPIN C PORT ;
- MACRO CELL FROMPIN IN TOPIN OUT ;
- MACRO CELL THRUPIN PORT ;
END TIMINGDISABLES
)";

void checkTimingDisables(const char* file) {
  std::ifstream input(file);
  const std::string output((std::istreambuf_iterator<char>(input)), {});
  if (output.find(timingDisables) == std::string::npos) {
    throw std::runtime_error(std::string(file) + " changed the timing disable records");
  }
}

void checkPattern(const char* file) {
  std::ifstream input(file);
  std::string token;
  int patterns = 0;
  while (input >> token) {
    if (token != "PATTERN") continue;
    if (!(input >> token) || token != "5_F_1_0") {
      throw std::runtime_error(std::string(file) + " changed the DEF via cut-pattern token");
    }
    ++patterns;
  }
  if (patterns != 1) {
    throw std::runtime_error(std::string(file) + " should contain exactly one via cut pattern");
  }
}
} // namespace

int main() {
  // The six-row cut pattern also occurs in ISPD19 test3.
  std::ofstream input("input.def");
  input << R"(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN cuts ;
UNITS DISTANCE MICRONS 2000 ;
VIAS 1 ;
- M4_M3_12 + VIARULE M4_M3 + CUTSIZE 100 100
  + LAYERS Metal3 Via3 Metal4 + CUTSPACING 400 150
  + ENCLOSURE 120 25 120 25 + ROWCOL 6 2 + PATTERN 5_F_1_0 ;
END VIAS
)" << timingDisables << R"(END DESIGN
)";
  input.close();
  if (!input) throw std::runtime_error("Failed to create the input DEF");

  fr::frDesign design;
  auto block = std::make_unique<fr::frBlock>();
  design.setTopBlock(block);
  fr::io::Writer writer(&design);
  fr::io::ReferenceDef source("input.def", "ta.def");
  writer.writeFromTA(source, "ta.def");
  checkPattern("ta.def");
  checkTimingDisables("ta.def");
  fr::io::ReferenceDef fromTA("ta.def", "dr.def");
  writer.writeFromDR(fromTA, "dr.def");
  checkPattern("dr.def");
  checkTimingDisables("dr.def");
}
