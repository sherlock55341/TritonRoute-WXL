// Check the parser status and its END DESIGN event, including on partial files.
#include <cstdio>
#include <string_view>
#include "defrReader.hpp"

using namespace LefDefParser;

struct ParseResult {
  bool complete = false;
  bool trailingData = false;
};

static void diagnostic(defiUserData data, const char* message) {
  // The reader reports extra tokens after END DESIGN as informational.
  if (std::string_view(message).find("INFO (DEFPARS-8000):") == 0) {
    static_cast<ParseResult*>(data)->trailingData = true;
  }
  std::fputs(message, stderr);
}

static int designEnd(defrCallbackType_e, void*, defiUserData data) {
  static_cast<ParseResult*>(data)->complete = true;
  return 0;
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  FILE* input = std::fopen(argv[1], "r");
  if (!input) return 2;
  ParseResult result;
  defrInitSession(1);
  defrSetContextWarningLogFunction(diagnostic);
  defrSetDesignEndCbk(designEnd);
  const int status = defrRead(input, argv[1], &result, 1);
  std::fclose(input);
  defrClear();
  return status == 0 && result.complete && !result.trailingData ? 0 : 1;
}
