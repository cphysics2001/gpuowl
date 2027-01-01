// Host test only. Device discovery and proof handling must never run here.
#include "clwrap.h"
#include "gpuid.h"
#include "Proof.h"
#include "version.h"
#include <cstdlib>

const char *VERSION = "hybrid7-host-test";
vector<cl_device_id> getAllDeviceIDs() { abort(); }
string getDeviceName(cl_device_id) { abort(); }
string getBoardName(cl_device_id) { abort(); }
bool isAmdGpu(cl_device_id) { abort(); }
bool hasFP64(cl_device_id) { abort(); }
string getDriverVersion(cl_device_id) { abort(); }
string getDriverVersionByPos(int) { abort(); }
string getBdfFromDevice(cl_device_id) { abort(); }
cl_device_id getDevice(u32) { abort(); }
string getUidFromBdf(const string&) { abort(); }
int getPosFromBdf(const string&) { abort(); }
int getPosFromUid(const string&) { abort(); }
string getUidFromPos(int) { abort(); }
int getPosFromPlatformDevice(int, int) { abort(); }
string getPlatformDeviceFromPos(int) { abort(); }
u32 ProofSet::bestPower(u64) { abort(); }
double ProofSet::diskUsageGB(u64, u32) { abort(); }

// Match the delimiter helper in src/tune.cpp (Mihai Preda). Linking
// the rest of that file would require a GPU backend.
vector<string> split(const string& s, char delim) {
  vector<string> ret;
  size_t start = 0;
  while (true) {
    size_t const p = s.find(delim, start);
    if (p == string::npos) {
      ret.push_back(s.substr(start));
      break;
    }
    ret.push_back(s.substr(start, p - start));
    start = p + 1;
  }
  return ret;
}
