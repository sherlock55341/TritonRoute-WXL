// Check the parser status and its END DESIGN event, including on partial files.
#include <cstdio>
#include "defrReader.hpp"

using namespace LefDefParser;

static int designEnd(defrCallbackType_e, void*, defiUserData data) {
  *static_cast<bool*>(data) = true;
  return 0;
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  FILE* input = std::fopen(argv[1], "r");
  if (!input) return 2;
  bool complete = false;
  defrInitSession(1);
  defrSetDesignEndCbk(designEnd);
  const int status = defrRead(input, argv[1], &complete, 1);
  std::fclose(input);
  defrClear();
  return status == 0 && complete ? 0 : 1;
}
