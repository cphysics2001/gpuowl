// Host-only. Run from an empty scratch directory, see HYBRID7.md.
#include "TuneHybrid7.h"
#include "TuneEntry.h"
#include <iostream>
#include <fstream>
#include <stdexcept>
#include <set>
#include <string>
#include <filesystem>

using Map = TuneTimingConfig;
using hybrid7::Options;
using hybrid7::Choices;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (false)

static Map base(const Args& a) {
  Map c{{"INPLACE","1"},{"INPLACE_TILE61","8"},{"NTT_TRANSPOSE61","1"},
        {"SHUFL_BYTES_H61","8"},{"SCALE61_FOLD","1"}};
  hybrid7::initialize([&](const char* k,int fallback){
    c[k] = std::to_string(a.value(k, fallback));
  });
  return c;
}

static void validate(const Map& row) {
  auto val = [&](const std::string& k){ return std::stoi(row.at(k)); };
  for (std::string field : {"31", "61"}) {
    if (val("SCALE"+field+"_PFA")) {
      CHECK(val("PFA_TABLE"+field) == 1);
      CHECK(val("PFA_TABLE_IN") && val("PFA_TABLE_OUT"));
    }
  }
  CHECK(!row.contains("NTT_WEIGHT_TABLE"));
  if (val("VECTOR_EXCHANGE61")) {
    CHECK(val("VECTORPAD61")==3 && val("VECTOR_EXCHANGE61")==14);
    CHECK(val("TAIL_KERNELS")==2 && !val("ZEROHACK_H") && val("SHUFL_BYTES_H61")==16);
  }
}

int main() try {
  // Never replace a user's tune file.
  CHECK(!std::filesystem::exists("tune.txt") && !std::filesystem::exists("tune.txt.new"));
  const FFTConfig target{"4:512:7:512:202"};
  const FFTConfig smaller{"1:512:8:512:202"};
  std::cout << "FFT capacity " << target.maxExp() << std::endl;
  CHECK(target.maxExp()==183419296);
  CHECK(hybrid7::eligible(true,true,target.shape));
  CHECK(!hybrid7::eligible(false,true,target.shape));
  CHECK(!hybrid7::eligible(true,false,target.shape));
  for (auto spec : {"1:512:7:512:202", "4:512:6:512:202", "4:512:8:512:202",
                    "4:1K:7:256:101", "4:256:7:1K:101", "2:512:9:512:202", "1:512:9:512:202"})
    CHECK(!hybrid7::eligible(true,true,FFTConfig{spec}.shape));
  Args args(true);
  auto current = base(args);
  unsigned groups=0, measured=0, duplicates=0;
  // Drive the production option generator with deterministic choices. Use
  // the same identity as the native execution tuner for each full state.
  hybrid7::refine(args,current,0,[&](const char*, const Choices& choices){
    ++groups;
    std::set<Map> seen{tuneTimingIdentity(current,true,7)};
    Map winner=current;
    for (const Options& changes : choices) {
      auto trial=current;
      for (const auto& [k,v]: changes) trial[k]=v;
      validate(trial);
      if (!seen.insert(tuneTimingIdentity(trial,true,7)).second) { ++duplicates; continue; }
      ++measured;
      if ((groups==1 && trial.at("SCALE61_DOT7")=="1") ||
          (groups==2 && trial.at("SCALE31_PFA")=="3") ||
          (groups==3 && trial.at("INPLACE_TILE61")=="16") ||
          (groups==4 && trial.at("VECTOR_EXCHANGE61")=="14")) winner=trial;
    }
    current=winner;
  });
  CHECK(groups==4 && measured==12 && duplicates==4);
  CHECK(current.at("SCALE61_DOT7")=="1" && current.at("SCALE61_PFA")=="3");
  CHECK(current.at("VECTOR_EXCHANGE61")=="14" && current.at("NTT_TRANSPOSE61")=="2");
  validate(current);

  unsigned guards=0;
  for (int tk : {0,1,2,3,11,13}) for (int option : {-1,0,2}) {
    for (int pad : {0,1}) for (int mul : {1,2}) {
      Args local(true);
      local.flags["TAIL_KERNELS"]=std::to_string(tk);
      local.flags["LDSPAD_H"]=std::to_string(pad);
      local.flags["LDSMUL_H"]=std::to_string(mul);
      auto cfg=base(local);
      cfg["INPLACE"]="0";
      bool exchange=false;
      hybrid7::refine(local,cfg,option,[&](const char*, const Choices& choices){
        for (auto const& c : choices) for (auto const& [key,v]: c) {
          CHECK(key!="NTT_TRANSPOSE61");
          if (key=="VECTOR_EXCHANGE61" && v=="14") exchange=true;
        }
      });
      CHECK(exchange==(tk==2 && option==0 && pad==1 && mul==1));
      ++guards;
    }
  }

  Args pinned(true);
  pinned.parse("-use ZEROHACK_H=1,SCALE61_DOT7=0,PFA_TABLE31=0");
  auto fixed=base(pinned);
  hybrid7::refine(pinned,fixed,0,[&](const char*, const Choices& choices){
    for (auto const& choice: choices) for (auto const& [key,val]: choice) {
      CHECK(!pinned.isCommandLineUse(key) || pinned.flags.at(key)==val);
      CHECK(key!="VECTOR_EXCHANGE61" || val=="0");
    }
  });
  auto withOverrides=pinned.withFftUses(target.spec(),{{"SCALE61_DOT7","1"}},false);
  CHECK(withOverrides.value("SCALE61_DOT7",1)==0);

  // Real profile serialization, parse, selection and shape isolation.
  std::ofstream("tune.txt") << "# keep comment\n";
  Options before{{"MULTI_Q","1"}};
  Options tuned(current.begin(),current.end());
  TuneEntry::writeTuneFile({{141.0,smaller,before},{156.0,target,tuned}});
  const auto saved=TuneEntry::readTuneFile(args);
  CHECK(saved.size()==2 && saved[0].uses==before && saved[1].uses==tuned);
  CHECK(TuneEntry::usesFor(args,target)==tuned);
  CHECK(TuneEntry::usesFor(args,smaller)==before);
  CHECK(TuneEntry::usesFor(args,FFTConfig{"4:512:6:512:202"}).empty());
  args.flags["SCALE61_DOT7"]="0";
  const auto applied=args.withFftUses(target.spec(),saved[1].uses,false);
  CHECK(applied.value("SCALE61_DOT7",0)==1 && args.value("SCALE61_DOT7",1)==0);
  CHECK(applied.value("VECTOR_EXCHANGE61",0)==14);
  std::string line;
  std::ifstream persisted("tune.txt");
  unsigned kept=0;
  while (std::getline(persisted,line)) if (line=="# keep comment") ++kept;
  CHECK(kept==1);
  std::cout << "PASS geometry routing, " << groups << " groups, " << measured
            << " distinct alternatives, " << duplicates << " skipped duplicates, "
            << guards << " tail/transpose guards, tune.txt round trip and settings precedence\n";
}
catch (const std::exception& e) { std::cerr << "FAIL " << e.what() << '\n'; return 1; }
catch (const char* message) { std::cerr << "FAIL " << message << '\n'; return 1; }
