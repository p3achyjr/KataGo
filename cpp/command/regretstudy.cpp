// REGRETSTUDY: oracle-regret study harness.
//
// For each position (sgf file + turn index), runs:
//   - oracle: a long search with "oracle" params on a fresh tree, plus a 1-ply NN eval of every legal move
//   - PUCT chain: self-play params, fresh tree, continued through a list of visit milestones (snapshot at each)
//   - PUCT fresh: self-play params, independent fresh trees at a list of visit counts
//   - Gumbel: p3achygo-style sequential halving at the root (KataGo PUCT below the root), at a list of (n,k)
// and writes one JSON line per position with full per-child statistics for every snapshot, so that all
// regret/signal analysis can be done offline.
//
// All values are written from the perspective of the player to move at the root ("pla"), except where noted.

#include "../core/global.h"
#include "../core/config_parser.h"
#include "../core/timer.h"
#include "../core/fileutils.h"
#include "../dataio/sgf.h"
#include "../neuralnet/modelversion.h"
#include "../neuralnet/nninputs.h"
#include "../search/search.h"
#include "../search/searchnode.h"
#include "../program/setup.h"
#include "../program/playutils.h"
#include "../program/play.h"
#include "../command/commandline.h"
#include "../main.h"
#include "../external/nlohmann_json/json.hpp"

#include <fstream>
#include <mutex>
#include <thread>
#include <set>
#include <map>
#include <cmath>

using namespace std;
using json = nlohmann::json;

namespace {

struct PosSpec {
  string id;
  string sgfPath;
  int turnIdx;
};

static double P(Player pla, double whiteVal) { return pla == P_WHITE ? whiteVal : -whiteVal; }

static string locStr(Loc loc, const Board& board) { return Location::toString(loc, board); }

static std::atomic<int64_t> numScoreSqFixes(0);
// KataGo's score-utility lookup asserts a valid stdev. Some NN outputs the harness evaluates outside normal search
// (1-ply child evals, leaf children) can carry whiteScoreMeanSq < whiteScoreMean^2 or non-finite values; clamp to stdev 0.
static double safeUtil(const Search* s, const NNOutput& o) {
  double m = o.whiteScoreMean, sq = o.whiteScoreMeanSq;
  if(std::isfinite(m) && std::isfinite(sq) && sq >= m * m)
    return s->studyGetUtilityFromNN(o);
  numScoreSqFixes++;
  NNOutput c(o);
  if(!std::isfinite(c.whiteScoreMean)) c.whiteScoreMean = 0.0f;
  c.whiteScoreMeanSq = c.whiteScoreMean * c.whiteScoreMean + 1e-3f;
  return s->studyGetUtilityFromNN(c);
}

static json nnOutputJson(const Search* s, const NNOutput* o, Player pla) {
  // pla = player to move at the node whose nn output this is is NOT assumed; values are given from `pla` perspective.
  json j;
  if(o == NULL)
    return j;
  j["wl"] = P(pla, (double)o->whiteWinProb - (double)o->whiteLossProb);
  j["nr"] = (double)o->whiteNoResultProb;
  j["score"] = P(pla, (double)o->whiteScoreMean);
  j["score_sq"] = (double)o->whiteScoreMeanSq;
  j["lead"] = P(pla, (double)o->whiteLead);
  j["util"] = P(pla, safeUtil(s, *o));
  j["stwe"] = (double)o->shorttermWinlossError;
  j["stse"] = (double)o->shorttermScoreError;
  j["vtl"] = (double)o->varTimeLeft;
  return j;
}

static json policyJson(const float* probs, const Board& board, int nnXLen, int nnYLen) {
  // move -> prob, legal moves only (illegal moves have prob < 0 in KataGo)
  json j = json::object();
  int policySize = NNPos::getPolicySize(nnXLen, nnYLen);
  for(int pos = 0; pos < policySize; pos++) {
    float p = probs[pos];
    if(p < 0)
      continue;
    Loc loc = NNPos::posToLoc(pos, board.x_size, board.y_size, nnXLen, nnYLen);
    if(loc == Board::NULL_LOC)
      continue;
    j[locStr(loc, board)] = (double)p;
  }
  return j;
}

// Snapshot of the root after a search.
static json snapshot(Search* s, const string& label, Player pla, const Board& board, bool includeTarget) {
  json j;
  j["label"] = label;
  j["root_visits"] = s->getRootVisits();
  const SearchNode* root = s->getRootNode();
  testAssert(root != NULL);
  {
    ReportedSearchValues rv = s->getRootValuesRequireSuccess();
    json r;
    r["wl"] = P(pla, rv.winLossValue);
    r["util"] = P(pla, rv.utility);
    r["score"] = P(pla, rv.expectedScore);
    r["score_stdev"] = rv.expectedScoreStdev;
    r["lead"] = P(pla, rv.lead);
    r["weight"] = rv.weight;
    double uAvg = root->stats.utilityAvg.load(std::memory_order_acquire);
    double uSq = root->stats.utilitySqAvg.load(std::memory_order_acquire);
    r["util_sq"] = uSq;
    r["util_var"] = std::max(0.0, uSq - uAvg * uAvg);
    j["root"] = r;
    j["root_nn"] = nnOutputJson(s, root->getNNOutput(), pla);
  }

  vector<AnalysisData> ad;
  s->getAnalysisData(ad, 0, false, 0, false);
  json ch = json::array();
  for(const AnalysisData& d : ad) {
    if(d.numVisits <= 0)
      continue;
    json c;
    c["m"] = locStr(d.move, board);
    c["n"] = d.numVisits;            // edge visits
    c["cn"] = d.childVisits;         // child node visits (graph search may differ)
    c["wl"] = P(pla, d.winLossValue);
    c["util"] = P(pla, d.utility);
    c["util_sq"] = d.utilitySqAvg;
    c["util_var"] = std::max(0.0, d.utilitySqAvg - d.utility * d.utility);
    c["score"] = P(pla, d.scoreMean);
    c["score_stdev"] = d.scoreStdev;
    c["lead"] = P(pla, d.lead);
    c["prior"] = d.policyPrior;
    c["lcb"] = P(pla, d.lcb);        // utility units; AnalysisData.lcb is white-perspective
    c["radius"] = d.radius;
    c["psv"] = d.playSelectionValue;
    c["ws"] = d.weightSum;
    c["order"] = d.order;
    if(d.node != NULL) {
      // child node's own nn output is from the child's perspective internally but stored white-perspective
      c["nn"] = nnOutputJson(s, d.node->getNNOutput(), pla);
    }
    ch.push_back(c);
  }
  j["children"] = ch;

  if(includeTarget) {
    // Self-play policy target, exactly as Play::extractPolicyTarget computes it.
    vector<Loc> locs;
    vector<double> vals;
    bool ok = s->getPlaySelectionValues(*root, locs, vals, NULL, 10.0, false);
    testAssert(ok);
    double sum = 0;
    for(double v : vals) sum += v;
    json t = json::object();
    for(size_t i = 0; i < locs.size(); i++) {
      if(vals[i] > 0)
        t[locStr(locs[i], board)] = vals[i] / sum;
    }
    j["target"] = t;
  }
  return j;
}

struct GumbelCand {
  Loc loc;
  double logit;
  double g;
  double qt;
};

// p3achygo gumbel.cc: SearchRoot (no early stopping, no over-search), with KataGo PUCT below the root.
static json runGumbel(
  Search* s, SearchParams gp, const Board& board, const BoardHistory& hist, Player pla,
  int n, int kInit, double noiseScaling, Rand& rand, const string& label
) {
  const double kVisit = 50.0;
  const double kValueScale = 1.0;
  s->setPosition(pla, board, hist);
  gp.maxVisits = 1;
  gp.maxPlayouts = (int64_t)1 << 50;
  s->setParams(gp);
  s->studyForcedRootSchedule.clear();
  s->studyForcedRootIdx.store(0);
  s->runWholeSearch(pla);

  const SearchNode* root = s->getRootNode();
  const NNOutput* rnn = root->getNNOutput();
  testAssert(rnn != NULL);
  const int nnXLen = rnn->nnXLen, nnYLen = rnn->nnYLen;
  const int policySize = NNPos::getPolicySize(nnXLen, nnYLen);
  // Copy the root prior and root NN utility NOW: later runWholeSearch calls may recompute and free the root's
  // NNOutput, so `rnn` must not be dereferenced after the first halving round.
  const vector<float> priorCopy(rnn->policyProbs, rnn->policyProbs + policySize); // root noise off, temp 1 -> raw prior
  const float* probs = priorCopy.data();
  const double initUtil = P(pla, safeUtil(s, *rnn));
  rnn = NULL;

  vector<GumbelCand> cands;
  vector<double> logitsAll(policySize, -1e30);
  vector<Loc> locAll(policySize, Board::NULL_LOC);
  for(int pos = 0; pos < policySize; pos++) {
    if(probs[pos] < 0)
      continue;
    Loc loc = NNPos::posToLoc(pos, board.x_size, board.y_size, nnXLen, nnYLen);
    if(loc == Board::NULL_LOC || !hist.isLegal(board, loc, pla))
      continue;
    double logit = log(std::max((double)probs[pos], 1e-30));
    logitsAll[pos] = logit;
    locAll[pos] = loc;
    double u = rand.nextDouble();
    u = std::min(std::max(u, 1e-12), 1.0 - 1e-12);
    double g = noiseScaling * (-log(-log(u)));
    cands.push_back(GumbelCand{loc, logit, g, 0.0});
  }
  int k = std::min((int)cands.size(), kInit);
  auto cmp = [](const GumbelCand& a, const GumbelCand& b) { return a.logit + a.g + a.qt > b.logit + b.g + b.qt; };
  std::sort(cands.begin(), cands.end(), cmp);

  // p3achygo log2: floor(log2(x)) for x>0
  auto ilog2 = [](int x) { int i = 1; while((x >> i) > 0) i++; return i - 1; };
  const int numRounds = std::max(ilog2(k), 1);
  int twv = 0;
  {
    int kt = k;
    while(kt > 1) { twv += (int)std::round((float)n / (float)(numRounds * kt)); kt /= 2; }
  }
  vector<Loc> topK;
  for(int i = 0; i < k; i++) topK.push_back(cands[i].loc);

  // Child value lookup, pla perspective
  auto childStats = [&](map<Loc, pair<int64_t,double>>& out) {
    out.clear();
    vector<AnalysisData> ad;
    s->getAnalysisData(ad, 0, false, 0, false);
    for(const AnalysisData& d : ad)
      if(d.numVisits > 0)
        out[d.move] = make_pair(d.numVisits, P(pla, d.utility));
  };

  json rounds = json::array();
  int64_t spent = 0;
  map<Loc, pair<int64_t,double>> cs;
  while(k > 1) {
    const int v = (int)std::round((float)n / (float)(numRounds * k));
    vector<Loc> sched;
    for(int vi = 0; vi < v; vi++)
      for(int i = 0; i < k; i++)
        sched.push_back(cands[i].loc);
    s->studyForcedRootSchedule = sched;
    s->studyForcedRootIdx.store(0);
    gp.maxVisits = s->getRootVisits() + (int64_t)sched.size();
    s->setParamsNoClearing(gp);
    s->runWholeSearch(pla);
    int64_t used = s->studyForcedRootIdx.load();
    testAssert(used >= (int64_t)sched.size());
    spent += (int64_t)sched.size();
    s->studyForcedRootSchedule.clear();

    childStats(cs);
    int64_t maxN = 0;
    for(auto& kv : cs) maxN = std::max(maxN, kv.second.first);
    for(int i = 0; i < k; i++) {
      auto it = cs.find(cands[i].loc);
      double q = it != cs.end() ? it->second.second : 0.0;
      cands[i].qt = (kVisit + (double)maxN) * kValueScale * q;
    }
    std::sort(cands.begin(), cands.begin() + k, cmp);
    json rj;
    rj["k"] = k; rj["v"] = v; rj["maxN"] = maxN;
    json order = json::array();
    for(int i = 0; i < k; i++) order.push_back(locStr(cands[i].loc, board));
    rj["order"] = order;
    rounds.push_back(rj);
    k /= 2;
  }

  // Improved policy (ComputeRootImprovedPolicy)
  childStats(cs);
  double wq = 0, vp = 0, vn = 0;
  for(int pos = 0; pos < policySize; pos++) {
    Loc loc = locAll[pos];
    if(loc == Board::NULL_LOC) continue;
    auto it = cs.find(loc);
    if(it != cs.end() && it->second.first > 0) {
      wq += probs[pos] * it->second.second;
      vp += probs[pos];
      vn += (double)it->second.first;
    }
  }
  double vmix = vn == 0 ? initUtil : (wq * vn / vp + initUtil) / (1.0 + vn);
  auto qnorm = [](double q) { return (q + 1.1) / 2.2; };
  const double visitAdv = 2.0 * log((double)twv + 1.0);
  vector<double> li(policySize, -1e30);
  double mx = -1e30;
  for(int pos = 0; pos < policySize; pos++) {
    Loc loc = locAll[pos];
    if(loc == Board::NULL_LOC) continue;
    bool inTop = std::find(topK.begin(), topK.end(), loc) != topK.end();
    double q = vmix;
    if(inTop) {
      auto it = cs.find(loc);
      q = it != cs.end() ? it->second.second : vmix;
    }
    li[pos] = logitsAll[pos] + (kVisit + visitAdv) * kValueScale * qnorm(q);
    mx = std::max(mx, li[pos]);
  }
  double z = 0;
  for(int pos = 0; pos < policySize; pos++) if(locAll[pos] != Board::NULL_LOC) z += exp(li[pos] - mx);
  json target = json::object();
  for(int pos = 0; pos < policySize; pos++) {
    if(locAll[pos] == Board::NULL_LOC) continue;
    double p = exp(li[pos] - mx) / z;
    if(p > 1e-9)
      target[locStr(locAll[pos], board)] = p;
  }

  json j = snapshot(s, label, pla, board, false);
  j["target"] = target;
  json gj;
  gj["n"] = n; gj["k"] = kInit; gj["twv"] = twv; gj["visits_spent"] = spent; gj["vmix"] = vmix; gj["init_util"] = initUtil;
  gj["chosen"] = locStr(cands[0].loc, board);
  j["policy_raw"] = policyJson(probs, board, nnXLen, nnYLen);  // the exact prior used for candidates and target
  json cj = json::array();
  // initial candidates with their logit, noise, final qtransform
  for(const GumbelCand& c : cands) {
    if(std::find(topK.begin(), topK.end(), c.loc) == topK.end()) continue;
    cj.push_back({locStr(c.loc, board), c.logit, c.g, c.qt});
  }
  gj["cands"] = cj;
  gj["rounds"] = rounds;
  j["gumbel"] = gj;
  return j;
}

static vector<int> parseIntList(const string& s) {
  vector<int> r;
  for(const string& t : Global::split(s, ','))
    if(Global::trim(t).size() > 0)
      r.push_back(Global::stringToInt(Global::trim(t)));
  return r;
}

} // namespace

int MainCmds::regretstudy(const vector<string>& args) {
  Board::initHash();
  ScoreValue::initTables();
  Rand seedRand;

  ConfigParser cfg;
  string modelFile, oracleCfgFile, spCfgFile, positionsFile, outputFile;
  int numWorkers;
  int64_t oracleVisits;
  string chainStr, freshStr, gumbelStr;
  int gumbelRepeats;
  bool skipOracle;
  double gumbelNoise;
  string gumbelBelowRoot;
  try {
    KataGoCommandLine cmd("Oracle-regret study harness");
    cmd.addConfigFileArg("", "");
    cmd.addModelFileArg();
    TCLAP::ValueArg<string> oracleCfgArg("", "oracle-config", "Search params config for the oracle", true, string(), "FILE");
    TCLAP::ValueArg<string> spCfgArg("", "sp-config", "Search params config for self-play-style searches", true, string(), "FILE");
    TCLAP::ValueArg<string> posArg("", "positions", "TSV: id sgfPath turnIdx", true, string(), "FILE");
    TCLAP::ValueArg<string> outArg("", "output", "Output jsonl (appended; ids already present are skipped)", true, string(), "FILE");
    TCLAP::ValueArg<int> workersArg("", "workers", "Concurrent positions", false, 128, "N");
    TCLAP::ValueArg<int64_t> oracleVisitsArg("", "oracle-visits", "Oracle visits", false, 5000, "N");
    TCLAP::ValueArg<string> chainArg("", "chain", "PUCT continuation milestones", false, "100,200,250,400,500,750,1000,1500,2000,3000", "LIST");
    TCLAP::ValueArg<string> freshArg("", "fresh", "PUCT fresh-tree visit counts", false, "500,1000,2000", "LIST");
    TCLAP::ValueArg<string> gumbelArg("", "gumbel", "Gumbel n:k list", false, "200:16,400:16,800:16", "LIST");
    TCLAP::ValueArg<int> gumbelRepArg("", "gumbel-repeats", "Independent repeats of each gumbel n:k", false, 1, "N");
    TCLAP::SwitchArg skipOracleArg("", "skip-oracle", "Skip oracle");
    TCLAP::ValueArg<double> gumbelNoiseArg("", "gumbel-noise", "Gumbel noise scale (p3achygo noise_scaling)", false, 1.0, "X");
    TCLAP::ValueArg<string> gumbelBelowArg("", "gumbel-params", "Search params below the gumbel root: sp or oracle", false, "sp", "sp|oracle");
    cmd.add(gumbelNoiseArg); cmd.add(gumbelBelowArg);
    cmd.add(oracleCfgArg); cmd.add(spCfgArg); cmd.add(posArg); cmd.add(outArg); cmd.add(workersArg);
    cmd.add(oracleVisitsArg); cmd.add(chainArg); cmd.add(freshArg); cmd.add(gumbelArg); cmd.add(gumbelRepArg);
    cmd.add(skipOracleArg);
    cmd.parseArgs(args);
    modelFile = cmd.getModelFile();
    cmd.getConfig(cfg);
    oracleCfgFile = oracleCfgArg.getValue();
    spCfgFile = spCfgArg.getValue();
    positionsFile = posArg.getValue();
    outputFile = outArg.getValue();
    numWorkers = workersArg.getValue();
    oracleVisits = oracleVisitsArg.getValue();
    chainStr = chainArg.getValue();
    freshStr = freshArg.getValue();
    gumbelStr = gumbelArg.getValue();
    gumbelRepeats = gumbelRepArg.getValue();
    skipOracle = skipOracleArg.getValue();
    gumbelNoise = gumbelNoiseArg.getValue();
    gumbelBelowRoot = gumbelBelowArg.getValue();
    if(gumbelBelowRoot != "sp" && gumbelBelowRoot != "oracle") throw StringError("-gumbel-params must be sp or oracle");
  }
  catch(TCLAP::ArgException& e) {
    cerr << "Error: " << e.error() << " for argument " << e.argId() << endl;
    return 1;
  }

  const vector<int> chain = parseIntList(chainStr);
  const vector<int> fresh = parseIntList(freshStr);
  vector<pair<int,int>> gumbels;
  for(const string& t : Global::split(gumbelStr, ',')) {
    vector<string> p = Global::split(Global::trim(t), ':');
    if(p.size() == 2) gumbels.push_back({Global::stringToInt(p[0]), Global::stringToInt(p[1])});
  }

  Logger logger(&cfg, true);
  ConfigParser oracleCfg(oracleCfgFile);
  ConfigParser spCfg(spCfgFile);
  SearchParams oracleParams = Setup::loadSingleParams(oracleCfg, Setup::SETUP_FOR_GTP);
  SearchParams spParams = Setup::loadSingleParams(spCfg, Setup::SETUP_FOR_OTHER);
  oracleParams.numThreads = 1;
  spParams.numThreads = 1;
  oracleParams.maxVisits = oracleVisits;
  oracleParams.maxPlayouts = (int64_t)1 << 50;
  oracleParams.maxTime = 1e20;
  spParams.maxPlayouts = (int64_t)1 << 50;
  spParams.maxTime = 1e20;
  SearchParams gumbelParams = gumbelBelowRoot == "oracle" ? oracleParams : spParams;
  logger.write("Gumbel: noise " + Global::doubleToString(gumbelNoise) + ", params below root: " + gumbelBelowRoot);
  gumbelParams.rootNoiseEnabled = false;
  gumbelParams.rootPolicyTemperature = 1.0;
  gumbelParams.rootPolicyTemperatureEarly = 1.0;
  gumbelParams.wideRootNoise = 0.0;

  // Positions
  vector<PosSpec> positions;
  {
    vector<string> lines = FileUtils::readFileLines(positionsFile, '\n');
    for(const string& line : lines) {
      string l = Global::trim(line);
      if(l.size() == 0 || l[0] == '#') continue;
      vector<string> f = Global::split(l, '\t');
      testAssert(f.size() >= 3);
      positions.push_back(PosSpec{f[0], f[1], Global::stringToInt(f[2])});
    }
  }
  set<string> done;
  {
    std::ifstream in(outputFile);
    string line;
    while(std::getline(in, line)) {
      try {
        json j = json::parse(line);
        done.insert(j["id"].get<string>());
      } catch(...) {}
    }
  }
  logger.write("Positions: " + Global::intToString((int)positions.size()) + " already done: " + Global::intToString((int)done.size()));

  NNEvaluator* nnEval;
  {
    Setup::initializeSession(cfg);
    nnEval = Setup::initializeNNEvaluator(
      modelFile, modelFile, "", cfg, logger, seedRand, numWorkers * 2,
      19, 19, Setup::MaxBatchSizeRequest::requireFromConfig(), true, false, Setup::SETUP_FOR_OTHER
    );
  }
  logger.write("Loaded net " + nnEval->getModelName());

  std::mutex queueMutex, outMutex;
  size_t nextIdx = 0;
  std::ofstream out(outputFile, std::ios::app);
  std::atomic<int> numDone(0);
  ClockTimer timer;

  auto worker = [&](int wid) {
    Search* oracleBot = new Search(oracleParams, nnEval, &logger, "oracle" + Global::intToString(wid) + "-" + Global::uint64ToString(seedRand.nextUInt64()));
    Search* spBot = new Search(spParams, nnEval, &logger, "sp" + Global::intToString(wid) + "-" + Global::uint64ToString(seedRand.nextUInt64()));
    Search* gBot = new Search(gumbelParams, nnEval, &logger, "gb" + Global::intToString(wid) + "-" + Global::uint64ToString(seedRand.nextUInt64()));
    // Continuing a search keeps the root NN output (symmetries + Dirichlet noise draw) instead of re-drawing it.
    spBot->studyKeepRootNNOutput = true;
    gBot->studyKeepRootNNOutput = true;
    NNResultBuf nnBuf;
    while(true) {
      PosSpec ps;
      {
        std::lock_guard<std::mutex> lock(queueMutex);
        while(nextIdx < positions.size() && done.count(positions[nextIdx].id)) nextIdx++;
        if(nextIdx >= positions.size()) break;
        ps = positions[nextIdx++];
      }
      try {
        ClockTimer posTimer;
        std::unique_ptr<CompactSgf> sgf = CompactSgf::loadFile(ps.sgfPath);
        Rules rules = sgf->getRulesOrFail();
        Board board;
        Player pla;
        BoardHistory hist;
        BoardHistoryModes modes = Search::resolveHistoryModes(spParams, nnEval);
        sgf->setupInitialBoardAndHist(rules, board, pla, hist, modes);
        sgf->playMovesAssumeLegal(board, pla, hist, ps.turnIdx);

        json rec;
        rec["id"] = ps.id;
        rec["sgf"] = ps.sgfPath;
        rec["turn"] = ps.turnIdx;
        rec["pla"] = PlayerIO::playerToString(pla);
        rec["komi"] = hist.rules.komi;
        rec["rules"] = hist.rules.toString();
        {
          std::ostringstream bs;
          Board::printBoard(bs, board, Board::NULL_LOC, &(hist.moveHistory));
          rec["board"] = bs.str();
          json mh = json::array();
          for(const Move& m : hist.moveHistory)
            mh.push_back({m.pla == P_BLACK ? "B" : "W", locStr(m.loc, board)});
          rec["move_history"] = mh;
          rec["ko_loc"] = board.ko_loc == Board::NULL_LOC ? string("") : locStr(board.ko_loc, board);
        }
        if(ps.turnIdx < (int)sgf->moves.size())
          rec["game_move"] = locStr(sgf->moves[ps.turnIdx].loc, board);
        // NN input features as written to training data, for validation against the npz row
        {
          MiscNNInputParams nnp;
          nnp.drawEquivalentWinsForWhite = spParams.drawEquivalentWinsForWhite;
          vector<float> rowBin(NNInputs::NUM_FEATURES_SPATIAL_V7 * 19 * 19);
          vector<float> rowGlobal(NNInputs::NUM_FEATURES_GLOBAL_V7);
          NNInputs::fillRowV7(board, hist, pla, nnp, 19, 19, false, rowBin.data(), rowGlobal.data());
          string bits;
          bits.reserve(rowBin.size());
          for(float f : rowBin) bits.push_back(f > 0.5f ? '1' : '0');
          rec["feat_bin"] = bits;
          rec["feat_global"] = rowGlobal;
        }
        Rand prand(string("regretstudy-") + ps.id);
        json snaps = json::array();

        // ---- oracle
        if(!skipOracle) {
          oracleBot->setPosition(pla, board, hist);
          oracleBot->runWholeSearch(pla);
          json o = snapshot(oracleBot, "oracle", pla, board, true);
          const NNOutput* rnn = oracleBot->getRootNode()->getNNOutput();
          o["policy_raw"] = policyJson(rnn->policyProbs, board, rnn->nnXLen, rnn->nnYLen);
          // 1-ply NN eval of every legal move (fills Q* for moves the oracle never visited)
          json ev = json::object();
          Player opp = getOpp(pla);
          for(int y = 0; y < board.y_size; y++) {
            for(int x = 0; x < board.x_size + 1; x++) {
              Loc loc = x == board.x_size ? (y == 0 ? Board::PASS_LOC : Board::NULL_LOC) : Location::getLoc(x, y, board.x_size);
              if(loc == Board::NULL_LOC) continue;
              if(!hist.isLegal(board, loc, pla)) continue;
              Board b2 = board;
              BoardHistory h2 = hist;
              h2.makeBoardMoveAssumeLegal(b2, loc, pla, NULL);
              MiscNNInputParams nnp;
              nnp.drawEquivalentWinsForWhite = oracleParams.drawEquivalentWinsForWhite;
              nnEval->evaluate(b2, h2, opp, nnp, nnBuf, false, false);
              const NNOutput* co = nnBuf.result.get();
              json e;
              e["wl"] = P(pla, (double)co->whiteWinProb - (double)co->whiteLossProb);
              e["util"] = P(pla, safeUtil(oracleBot, *co));
              e["score"] = P(pla, (double)co->whiteScoreMean);
              e["lead"] = P(pla, (double)co->whiteLead);
              e["stwe"] = (double)co->shorttermWinlossError;
              ev[locStr(loc, board)] = e;
            }
          }
          o["child_nn"] = ev;
          snaps.push_back(o);
        }

        // ---- PUCT chain (continuation on one tree)
        if(chain.size() > 0) {
          spBot->setPosition(pla, board, hist);
          bool first = true;
          for(int m : chain) {
            SearchParams p = spParams;
            p.maxVisits = m;
            spBot->setParamsNoClearing(p);
            spBot->runWholeSearch(pla);
            json sj = snapshot(spBot, "chain_" + Global::intToString(m), pla, board, true);
            if(first) {
              const NNOutput* rnn = spBot->getRootNode()->getNNOutput();
              sj["policy_raw"] = policyJson(rnn->policyProbs, board, rnn->nnXLen, rnn->nnYLen);
              sj["policy_noised"] = policyJson(rnn->getPolicyProbsMaybeNoised(), board, rnn->nnXLen, rnn->nnYLen);
              first = false;
            }
            snaps.push_back(sj);
          }
        }
        // ---- PUCT fresh trees
        for(int m : fresh) {
          SearchParams p = spParams;
          p.maxVisits = m;
          spBot->setParams(p);
          spBot->setPosition(pla, board, hist);
          spBot->runWholeSearch(pla);
          snaps.push_back(snapshot(spBot, "fresh_" + Global::intToString(m), pla, board, true));
        }
        // ---- Gumbel
        for(int rep = 0; rep < gumbelRepeats; rep++) {
          for(auto& nk : gumbels) {
            string label = "gumbel_" + Global::intToString(nk.first) + "_" + Global::intToString(nk.second) + "_r" + Global::intToString(rep);
            json gj = runGumbel(gBot, gumbelParams, board, hist, pla, nk.first, nk.second, gumbelNoise, prand, label);
            snaps.push_back(gj);
          }
        }
        rec["snaps"] = snaps;
        rec["secs"] = posTimer.getSeconds();
        {
          std::lock_guard<std::mutex> lock(outMutex);
          out << rec.dump() << "\n";
          out.flush();
        }
        int nd = ++numDone;
        if(nd % 10 == 0 || nd < 5) {
          logger.write("Done " + Global::intToString(nd) + " positions, " + Global::doubleToString(timer.getSeconds()) + "s, nnEvals " +
                       Global::int64ToString(nnEval->numRowsProcessed()) + " batches " + Global::int64ToString(nnEval->numBatchesProcessed()) +
                       " cachehits " + Global::int64ToString(nnEval->numCacheHits()) + " scoreSqFixes " + Global::int64ToString(numScoreSqFixes.load()));
        }
      }
      catch(const std::exception& e) {
        logger.write("ERROR position " + ps.id + ": " + e.what());
      }
    }
    delete oracleBot;
    delete spBot;
    delete gBot;
  };

  vector<std::thread> threads;
  for(int i = 0; i < numWorkers; i++)
    threads.push_back(std::thread(worker, i));
  for(auto& t : threads)
    t.join();

  logger.write("All done, " + Global::intToString(numDone.load()) + " positions in " + Global::doubleToString(timer.getSeconds()) + "s");
  delete nnEval;
  NeuralNet::globalCleanup();
  ScoreValue::freeTables();
  return 0;
}

// ======================================================================================================================
// flagmatch: uniform-visit bot vs flag + extend bot (base visits; if the 12-signal logistic flag fires, continue the
// same tree to ext visits). Both: the given search config (tournament settings), 1 thread, fresh tree every move.
// ======================================================================================================================
namespace {
struct FlagModel {
  vector<string> names; vector<double> mean, scale, coef; double intercept = 0, threshold = 0; int base = 750, ext = 2000;
};
static double fin(double x) { if(std::isnan(x)) return 0.0; if(std::isinf(x)) return x > 0 ? 1.7976931348623157e308 : -1.7976931348623157e308; return x; }

// Same formulas as tools/load.py::signals, applied to a snapshot() json and the raw root policy (policyJson).
static vector<double> flagSignals(const json& snap, const json& prior) {
  const double eps = 1e-6;
  vector<pair<string,double>> ranked;
  for(auto it = snap["target"].begin(); it != snap["target"].end(); ++it) ranked.push_back({it.key(), it.value().get<double>()});
  std::stable_sort(ranked.begin(), ranked.end(), [](const pair<string,double>& a, const pair<string,double>& b) { return a.second > b.second; });
  std::map<string, const json*> ch;
  for(const json& c : snap["children"]) ch[c["m"].get<string>()] = &c;
  string m1 = ranked[0].first; double p1 = ranked[0].second;
  string m2; double p2 = 0.0;
  if(ranked.size() > 1) { m2 = ranked[1].first; p2 = ranked[1].second; }
  const json* c1 = ch.count(m1) ? ch[m1] : NULL;
  const json* c2 = (m2.size() > 0 && ch.count(m2)) ? ch[m2] : NULL;
  auto var = [](const json* c) { return std::max((*c)["util_var"].get<double>(), 0.0); };
  auto nn = [](const json* c) { return std::max((*c)["n"].get<double>(), 1.0); };
  auto lcb = [&](const json* c) { return (*c)["util"].get<double>() - 1.96 * sqrt(var(c) / nn(c)); };
  auto ucb = [&](const json* c) { return (*c)["util"].get<double>() + 1.96 * sqrt(var(c) / nn(c)); };
  const json& rn = snap["root_nn"]; const json& r = snap["root"];
  vector<double> f;
  f.push_back(log(std::max(1 - p1, eps)));                                              // log_1m_top
  f.push_back((c1 && c2) ? lcb(c1) - ucb(c2) : 1.0);                                    // lcb_best_m_ucb_2nd
  f.push_back(fabs(rn["wl"].get<double>()));                                            // abs_root_nn_v
  { double s = 0; int k = 0; if(c1) { s += (*c1)["util_var"].get<double>(); k++; } if(c2) { s += (*c2)["util_var"].get<double>(); k++; }
    f.push_back(log((k ? s / k : std::nan("")) + eps)); }                                 // log_child_var_top2
  f.push_back(log(fabs(rn["wl"].get<double>() - r["wl"].get<double>()) + eps));         // log_abs_nn_minus_search_v
  f.push_back(log(r["util_var"].get<double>() + eps));                                  // log_root_var
  f.push_back(log(std::max(p1 - p2, eps)));                                             // log_top1_m_top2
  { double s = 0; int k = 0;
    for(const json* c : {c1, c2}) if(c && c->contains("nn") && (*c)["nn"].is_object() && !(*c)["nn"].empty()) { s += (*c)["nn"]["stwe"].get<double>(); k++; }
    f.push_back(k ? log(s / k + eps) : log(rn["stwe"].get<double>() + eps)); }           // log_nn_err_top2
  f.push_back((c1 && c2) ? log(fabs((*c1)["util"].get<double>() - (*c2)["util"].get<double>()) + eps) : 0.0); // log_abs_q1_m_q2
  { double t = 0;
    for(auto& kv : ranked) if(kv.second > 0) { double q = prior.contains(kv.first) ? prior[kv.first].get<double>() : 1e-10; t += kv.second * log(kv.second / std::max(q, 1e-10)); }
    f.push_back(log(t + eps)); }                                                         // log_kl_target_prior
  f.push_back(log(rn["stwe"].get<double>() + eps));                                     // log_nn_root_err
  { double z = 0, h = 0; for(auto it = prior.begin(); it != prior.end(); ++it) { double v = it.value().get<double>(); if(v > 0) z += v; }
    for(auto it = prior.begin(); it != prior.end(); ++it) { double v = it.value().get<double>() / z; if(v > 0) h -= v * log(v); }
    f.push_back(h); }                                                                    // prior_entropy
  for(double& x : f) x = fin(x);
  return f;
}
static double flagScore(const FlagModel& M, const vector<double>& f) {
  double d = M.intercept;
  for(size_t i = 0; i < f.size(); i++) d += M.coef[i] * (f[i] - M.mean[i]) / M.scale[i];
  return d;
}
} // namespace

int MainCmds::flagmatch(const vector<string>& args) {
  Board::initHash();
  ScoreValue::initTables();
  Rand seedRand;
  ConfigParser cfg;
  string modelFile, searchCfgFile, openingsFile, outputFile, flagFile, checkFile;
  int numWorkers, uniformVisits, maxMoves;
  try {
    KataGoCommandLine cmd("Flag + extend match");
    cmd.addConfigFileArg("", "");
    cmd.addModelFileArg();
    TCLAP::ValueArg<string> sArg("", "search-config", "Search params for both bots", true, string(), "FILE");
    TCLAP::ValueArg<string> oArg("", "openings", "TSV: id sgfPath turnIdx (each opening is played twice, colours swapped)", false, string(), "FILE");
    TCLAP::ValueArg<string> outArg("", "output", "Output jsonl, one line per game (appended; done games skipped)", false, string(), "FILE");
    TCLAP::ValueArg<string> fArg("", "flag-model", "flagmodel.json", true, string(), "FILE");
    TCLAP::ValueArg<string> cArg("", "check-jsonl", "Only compute flag scores on chain_<base> snapshots of a regretstudy jsonl and print", false, string(), "FILE");
    TCLAP::ValueArg<int> wArg("", "workers", "Concurrent games", false, 200, "N");
    TCLAP::ValueArg<int> uArg("", "uniform-visits", "Visits of the uniform bot", false, 1000, "N");
    TCLAP::ValueArg<int> mArg("", "max-moves", "Score the game after this many moves", false, 700, "N");
    cmd.add(sArg); cmd.add(oArg); cmd.add(outArg); cmd.add(fArg); cmd.add(cArg); cmd.add(wArg); cmd.add(uArg); cmd.add(mArg);
    cmd.parseArgs(args);
    modelFile = cmd.getModelFile(); cmd.getConfig(cfg);
    searchCfgFile = sArg.getValue(); openingsFile = oArg.getValue(); outputFile = outArg.getValue(); flagFile = fArg.getValue();
    checkFile = cArg.getValue(); numWorkers = wArg.getValue(); uniformVisits = uArg.getValue(); maxMoves = mArg.getValue();
  }
  catch(TCLAP::ArgException& e) { cerr << "Error: " << e.error() << " for argument " << e.argId() << endl; return 1; }

  FlagModel M;
  {
    json j = json::parse(FileUtils::readFile(flagFile));
    M.names = j["signals"].get<vector<string>>(); M.mean = j["mean"].get<vector<double>>(); M.scale = j["scale"].get<vector<double>>();
    M.coef = j["coef"].get<vector<double>>(); M.intercept = j["intercept"]; M.threshold = j["threshold"]; M.base = j["base"]; M.ext = j["ext"];
  }
  if(checkFile.size() > 0) {
    std::ifstream in(checkFile); string line;
    while(std::getline(in, line)) {
      json rec = json::parse(line); const json* sb = NULL; const json* s100 = NULL;
      for(const json& s : rec["snaps"]) { if(s["label"] == "chain_" + Global::intToString(M.base)) sb = &s; if(s["label"] == "chain_100") s100 = &s; }
      if(!sb || !s100) continue;
      cout << rec["id"].get<string>() << " " << Global::strprintf("%.9f", flagScore(M, flagSignals(*sb, (*s100)["policy_raw"]))) << endl;
    }
    return 0;
  }

  Logger logger(&cfg, true);
  ConfigParser sCfg(searchCfgFile);
  SearchParams params = Setup::loadSingleParams(sCfg, Setup::SETUP_FOR_GTP);
  params.numThreads = 1; params.maxPlayouts = (int64_t)1 << 50; params.maxTime = 1e20;

  vector<PosSpec> openings;
  for(const string& line : FileUtils::readFileLines(openingsFile, '\n')) {
    string l = Global::trim(line); if(l.size() == 0 || l[0] == '#') continue;
    vector<string> f = Global::split(l, '\t'); testAssert(f.size() >= 3);
    openings.push_back(PosSpec{f[0], f[1], Global::stringToInt(f[2])});
  }
  set<string> done;
  { std::ifstream in(outputFile); string line; while(std::getline(in, line)) { try { done.insert(json::parse(line)["game"].get<string>()); } catch(...) {} } }
  vector<pair<int,int>> games;  // (opening idx, flag colour: 0 black 1 white)
  for(int i = 0; i < (int)openings.size(); i++) for(int c = 0; c < 2; c++)
    if(!done.count(openings[i].id + (c == 0 ? "-fB" : "-fW"))) games.push_back({i, c});
  logger.write("Games to play: " + Global::intToString((int)games.size()) + " (done " + Global::intToString((int)done.size()) + ")");

  NNEvaluator* nnEval;
  {
    Setup::initializeSession(cfg);
    nnEval = Setup::initializeNNEvaluator(modelFile, modelFile, "", cfg, logger, seedRand, numWorkers * 2,
      19, 19, Setup::MaxBatchSizeRequest::requireFromConfig(), true, false, Setup::SETUP_FOR_OTHER);
  }
  logger.write("Loaded net " + nnEval->getModelName());

  std::mutex qm, om; size_t next = 0; std::ofstream out(outputFile, std::ios::app);
  std::atomic<int> nDone(0), flagWins(0), unifWins(0);

  auto worker = [&](int wid) {
    Search* ub = new Search(params, nnEval, &logger, "u" + Global::intToString(wid) + "-" + Global::uint64ToString(seedRand.nextUInt64()));
    Search* fb = new Search(params, nnEval, &logger, "f" + Global::intToString(wid) + "-" + Global::uint64ToString(seedRand.nextUInt64()));
    fb->studyKeepRootNNOutput = true;
    while(true) {
      pair<int,int> g;
      { std::lock_guard<std::mutex> lock(qm); if(next >= games.size()) break; g = games[next++]; }
      const PosSpec& op = openings[g.first];
      Player flagPla = g.second == 0 ? P_BLACK : P_WHITE;
      string gid = op.id + (g.second == 0 ? "-fB" : "-fW");
      try {
        std::unique_ptr<CompactSgf> sgf = CompactSgf::loadFile(op.sgfPath);
        Rules rules = sgf->getRulesOrFail();
        Board board; Player pla; BoardHistory hist;
        sgf->setupInitialBoardAndHist(rules, board, pla, hist, Search::resolveHistoryModes(params, nnEval));
        sgf->playMovesAssumeLegal(board, pla, hist, op.turnIdx);
        int64_t fVis = 0, uVis = 0; int fMoves = 0, uMoves = 0, fExt = 0; int consecLow[2] = {0, 0};
        json mv = json::array(); json ds = json::array();
        int nMoves = 0; bool resigned = false;
        while(!hist.isGameFinished && nMoves < maxMoves) {
          bool isFlag = pla == flagPla;
          Search* bot = isFlag ? fb : ub;
          SearchParams p = params;
          p.maxVisits = isFlag ? M.base : uniformVisits;
          bot->setParams(p);
          bot->setPosition(pla, board, hist);
          bot->runWholeSearch(pla);
          if(isFlag) {
            json snap = snapshot(bot, "b", pla, board, true);
            const NNOutput* rnn = bot->getRootNode()->getNNOutput();
            json prior = policyJson(rnn->policyProbs, board, rnn->nnXLen, rnn->nnYLen);
            double d = flagScore(M, flagSignals(snap, prior));
            ds.push_back(std::round(d * 1000) / 1000);
            if(d > M.threshold) {
              p.maxVisits = M.ext; bot->setParamsNoClearing(p); bot->runWholeSearch(pla); fExt++;
            }
          }
          int64_t v = bot->getRootVisits();
          if(isFlag) { fVis += v; fMoves++; } else { uVis += v; uMoves++; }
          ReportedSearchValues rv = bot->getRootValuesRequireSuccess();
          double ownWL = pla == P_WHITE ? rv.winLossValue : -rv.winLossValue;
          int pi = pla == P_BLACK ? 0 : 1;
          consecLow[pi] = ownWL < -0.90 ? consecLow[pi] + 1 : 0;
          if(consecLow[pi] >= 3 && nMoves >= 40) { hist.setWinnerByResignation(getOpp(pla)); resigned = true; break; }
          Loc loc = bot->getChosenMoveLoc();
          if(loc == Board::NULL_LOC || !hist.isLegal(board, loc, pla)) throw StringError("bad move");
          mv.push_back(locStr(loc, board));
          hist.makeBoardMoveAssumeLegal(board, loc, pla, NULL);
          pla = getOpp(pla); nMoves++;
        }
        if(!hist.isGameFinished) hist.endAndScoreGameNow(board);
        json r;
        r["game"] = gid; r["opening"] = op.id; r["sgf"] = op.sgfPath; r["turn"] = op.turnIdx;
        r["flag_color"] = flagPla == P_BLACK ? "B" : "W"; r["rules"] = hist.rules.toString(); r["komi"] = hist.rules.komi;
        r["winner"] = hist.winner == P_BLACK ? "B" : hist.winner == P_WHITE ? "W" : "draw";
        r["flag_result"] = hist.winner == flagPla ? 1.0 : hist.winner == getOpp(flagPla) ? 0.0 : 0.5;
        r["score_w_minus_b"] = hist.finalWhiteMinusBlackScore; r["resigned"] = resigned; r["no_result"] = hist.isNoResult;
        r["moves"] = nMoves; r["flag_moves"] = fMoves; r["flag_visits"] = fVis; r["flag_ext"] = fExt;
        r["unif_moves"] = uMoves; r["unif_visits"] = uVis; r["move_list"] = mv; r["flag_scores"] = ds;
        double res = r["flag_result"];
        if(res == 1.0) flagWins++; else if(res == 0.0) unifWins++;
        int nd = ++nDone;
        { std::lock_guard<std::mutex> lock(om); out << r.dump() << endl; out.flush(); }
        logger.write(Global::strprintf("game %s done (%d): flag %s, %d moves, flag avg visits %.0f, ext %.1f%% | running flag %d - %d unif",
          gid.c_str(), nd, res == 1.0 ? "WIN" : res == 0.0 ? "LOSS" : "DRAW", nMoves, fMoves ? (double)fVis / fMoves : 0.0,
          fMoves ? 100.0 * fExt / fMoves : 0.0, flagWins.load(), unifWins.load()));
      } catch(const std::exception& e) {
        logger.write("ERROR game " + gid + ": " + e.what());
      }
    }
    delete ub; delete fb;
  };
  vector<std::thread> threads;
  for(int i = 0; i < numWorkers; i++) threads.push_back(std::thread(worker, i));
  for(auto& t : threads) t.join();
  logger.write(Global::strprintf("All done: flag %d - %d uniform", flagWins.load(), unifWins.load()));
  delete nnEval; NeuralNet::globalCleanup();
  return 0;
}

// ======================================================================================================================
// reuseplay: self-play games (one bot plays both colours) WITH tree reuse between moves, as KataGo plays. Measures per
// move the visits carried over from the previous move's tree, the new visits added, and the NN cache queries / hits /
// forced (cache-skipping) evaluations made by this move's search. Modes:
//   static  : maxVisits = U every move (maxVisits counts reused visits, as in KataGo)
//   dynamic : maxVisits = base; score the root with the flag model; if flagged, continue the same tree to ext.
// The flag prior is the untempered 1-symmetry raw NN policy at the root (a 1-visit search with -prior-config), as in
// the study's cached signals; its NN query is excluded from the counters.
// ======================================================================================================================
int MainCmds::reuseplay(const vector<string>& args) {
  Board::initHash();
  ScoreValue::initTables();
  Rand seedRand;
  ConfigParser cfg;
  string modelFile, searchCfgFile, priorCfgFile, openingsFile, outputFile, flagFile, mode;
  int numWorkers, uniformVisits, maxMoves, cheapVisits; bool reuse; double cheapProb;
  try {
    KataGoCommandLine cmd("Self-play with tree reuse: visit and NN cache accounting");
    cmd.addConfigFileArg("", "");
    cmd.addModelFileArg();
    TCLAP::ValueArg<string> sArg("", "search-config", "Search params (self-play)", true, string(), "FILE");
    TCLAP::ValueArg<string> pArg("", "prior-config", "Params of the 1-visit prior search (oracle config)", true, string(), "FILE");
    TCLAP::ValueArg<string> oArg("", "openings", "TSV: id sgfPath turnIdx", true, string(), "FILE");
    TCLAP::ValueArg<string> outArg("", "output", "Output jsonl, one line per game (appended; done games skipped)", true, string(), "FILE");
    TCLAP::ValueArg<string> fArg("", "flag-model", "flag model json (dynamic mode)", false, string(), "FILE");
    TCLAP::ValueArg<string> mdArg("", "mode", "static or dynamic", true, string(), "MODE");
    TCLAP::ValueArg<int> wArg("", "workers", "Concurrent games", false, 100, "N");
    TCLAP::ValueArg<int> uArg("", "uniform-visits", "Visits in static mode", false, 1000, "N");
    TCLAP::ValueArg<int> mArg("", "max-moves", "Score the game after this many moves", false, 700, "N");
    TCLAP::ValueArg<int> rArg("", "reuse", "1 = keep the subtree between moves (KataGo default), 0 = fresh tree every move", false, 1, "B");
    cmd.add(sArg); cmd.add(pArg); cmd.add(oArg); cmd.add(outArg); cmd.add(fArg); cmd.add(mdArg); cmd.add(wArg); cmd.add(uArg);
    TCLAP::ValueArg<double> cpArg("", "cheap-prob", "Self-play playout cap randomisation: prob. of a cheap search (tree kept, no root noise, not recorded); full searches then start from a cleared tree", false, 0.0, "P");
    TCLAP::ValueArg<int> cvArg("", "cheap-visits", "Visits of a cheap search", false, 350, "N");
    cmd.add(mArg); cmd.add(rArg); cmd.add(cpArg); cmd.add(cvArg);
    cmd.parseArgs(args);
    modelFile = cmd.getModelFile(); cmd.getConfig(cfg);
    searchCfgFile = sArg.getValue(); priorCfgFile = pArg.getValue(); openingsFile = oArg.getValue(); outputFile = outArg.getValue();
    flagFile = fArg.getValue(); mode = mdArg.getValue(); numWorkers = wArg.getValue(); uniformVisits = uArg.getValue();
    maxMoves = mArg.getValue(); reuse = rArg.getValue() != 0; cheapProb = cpArg.getValue(); cheapVisits = cvArg.getValue();
  }
  catch(TCLAP::ArgException& e) { cerr << "Error: " << e.error() << " for argument " << e.argId() << endl; return 1; }
  if(mode != "static" && mode != "dynamic") { cerr << "mode must be static or dynamic" << endl; return 1; }
  const bool dynamic = mode == "dynamic";

  FlagModel M;
  if(dynamic) {
    json j = json::parse(FileUtils::readFile(flagFile));
    M.names = j["signals"].get<vector<string>>(); M.mean = j["mean"].get<vector<double>>(); M.scale = j["scale"].get<vector<double>>();
    M.coef = j["coef"].get<vector<double>>(); M.intercept = j["intercept"]; M.threshold = j["threshold"]; M.base = j["base"]; M.ext = j["ext"];
  }

  Logger logger(&cfg, true);
  ConfigParser sCfg(searchCfgFile), pCfg(priorCfgFile);
  SearchParams params = Setup::loadSingleParams(sCfg, Setup::SETUP_FOR_OTHER);
  params.numThreads = 1; params.maxPlayouts = (int64_t)1 << 50; params.maxTime = 1e20;
  SearchParams priorParams = Setup::loadSingleParams(pCfg, Setup::SETUP_FOR_GTP);
  priorParams.numThreads = 1; priorParams.maxVisits = 1; priorParams.maxPlayouts = (int64_t)1 << 50; priorParams.maxTime = 1e20;

  vector<PosSpec> openings;
  for(const string& line : FileUtils::readFileLines(openingsFile, '\n')) {
    string l = Global::trim(line); if(l.size() == 0 || l[0] == '#') continue;
    vector<string> f = Global::split(l, '\t'); testAssert(f.size() >= 3);
    openings.push_back(PosSpec{f[0], f[1], Global::stringToInt(f[2])});
  }
  set<string> done;
  { std::ifstream in(outputFile); string line; while(std::getline(in, line)) { try { done.insert(json::parse(line)["game"].get<string>()); } catch(...) {} } }
  vector<int> games;
  for(int i = 0; i < (int)openings.size(); i++) if(!done.count(openings[i].id)) games.push_back(i);
  const bool selfplay = cheapProb > 0;
  if(selfplay && reuse) { cerr << "-cheap-prob > 0 (self-play) requires -reuse 0: full searches clear the tree, cheap ones keep it" << endl; return 1; }
  logger.write("Games to play: " + Global::intToString((int)games.size()) + " mode " + mode + (selfplay ? " selfplay" : reuse ? " reuse" : " fresh"));

  NNEvaluator* nnEval;
  {
    Setup::initializeSession(cfg);
    nnEval = Setup::initializeNNEvaluator(modelFile, modelFile, "", cfg, logger, seedRand, numWorkers * 2,
      19, 19, Setup::MaxBatchSizeRequest::requireFromConfig(), true, false, Setup::SETUP_FOR_OTHER);
  }
  logger.write("Loaded net " + nnEval->getModelName());

  std::mutex qm, om; size_t next = 0; std::ofstream out(outputFile, std::ios::app);
  std::atomic<int> nDone(0);
  auto worker = [&](int wid) {
    Search* bot = new Search(params, nnEval, &logger, "r" + Global::intToString(wid) + "-" + Global::uint64ToString(seedRand.nextUInt64()));
    Rand wrand(seedRand.nextUInt64());
    Search* pb = new Search(priorParams, nnEval, &logger, "p" + Global::intToString(wid) + "-" + Global::uint64ToString(seedRand.nextUInt64()));
    while(true) {
      int gi;
      { std::lock_guard<std::mutex> lock(qm); if(next >= games.size()) break; gi = games[next++]; }
      const PosSpec& op = openings[gi];
      try {
        std::unique_ptr<CompactSgf> sgf = CompactSgf::loadFile(op.sgfPath);
        Rules rules = sgf->getRulesOrFail();
        Board board; Player pla; BoardHistory hist;
        sgf->setupInitialBoardAndHist(rules, board, pla, hist, Search::resolveHistoryModes(params, nnEval));
        sgf->playMovesAssumeLegal(board, pla, hist, op.turnIdx);
        bot->setParams(params);
        bot->setPosition(pla, board, hist);
        json V0 = json::array(), V1 = json::array(), V2 = json::array(), EX = json::array(), DS = json::array();
        json WL = json::array(), NV = json::array(), PP = json::array(), PM = json::array(), MV = json::array();  // REGRETSTUDY: Black-persp search/NN value, played-move prior, max prior
        json NQ = json::array(), NH = json::array(), NS = json::array(), CH = json::array();
        int consecLow[2] = {0, 0}; int nMoves = 0; bool resigned = false;
        while(!hist.isGameFinished && nMoves < maxMoves) {
          // KataGo self-play (play.cpp): a cheap search keeps the tree and drops root noise; a full search clears the tree,
          // runs 10 visits to set the score-utility centre, then the full search.
          const bool cheap = selfplay && wrand.nextBool(cheapProb);
          if(!reuse && !selfplay) bot->setPosition(pla, board, hist);
          if(selfplay && !cheap) bot->clearSearch();
          int64_t v0 = bot->getRootVisits();
          uint64_t q0 = NNEvaluator::tlCacheQueries, h0 = NNEvaluator::tlCacheHits, s0 = NNEvaluator::tlSkipCache;
          uint64_t pq = 0, ph = 0, ps = 0;
          SearchParams p = params;
          bot->studyKeepRootNNOutput = false;
          if(cheap) {
            p.maxVisits = cheapVisits; p.rootNoiseEnabled = false; p.rootPolicyTemperature = 1.0; p.rootPolicyTemperatureEarly = 1.0;
            p.rootFpuLossProp = p.fpuLossProp; p.rootFpuReductionMax = p.fpuReductionMax; p.rootDesiredPerChildVisitsCoeff = 0.0;
            p.rootNumSymmetriesToSample = 1;
            bot->setParamsNoClearing(p);
            bot->runWholeSearch(pla);
            p = params;
          }
          else {
            if(selfplay) { p.maxVisits = 10; bot->setParamsNoClearing(p); bot->runWholeSearch(pla); p = params; }
            p.maxVisits = dynamic ? M.base : uniformVisits;
            bot->setParamsNoClearing(p);
            bot->runWholeSearch(pla);
          }
          int64_t v1 = bot->getRootVisits();
          int ext = 0; double d = 0;
          if(dynamic && !cheap) {
            json snap = snapshot(bot, "b", pla, board, true);
            uint64_t a = NNEvaluator::tlCacheQueries, b = NNEvaluator::tlCacheHits, c = NNEvaluator::tlSkipCache;
            pb->setPosition(pla, board, hist);
            pb->runWholeSearch(pla);
            pq = NNEvaluator::tlCacheQueries - a; ph = NNEvaluator::tlCacheHits - b; ps = NNEvaluator::tlSkipCache - c;
            const NNOutput* rnn = pb->getRootNode()->getNNOutput();
            json prior = policyJson(rnn->policyProbs, board, rnn->nnXLen, rnn->nnYLen);
            d = flagScore(M, flagSignals(snap, prior));
            if(d > M.threshold) {
              ext = 1;
              p.maxVisits = M.ext;
              bot->studyKeepRootNNOutput = true;
              bot->setParamsNoClearing(p);
              bot->runWholeSearch(pla);
              bot->studyKeepRootNNOutput = false;
            }
          }
          int64_t v2 = bot->getRootVisits();
          V0.push_back(v0); V1.push_back(v1); V2.push_back(v2); EX.push_back(ext); DS.push_back(std::round(d * 1000) / 1000);
          NQ.push_back(NNEvaluator::tlCacheQueries - q0 - pq); NH.push_back(NNEvaluator::tlCacheHits - h0 - ph);
          NS.push_back(NNEvaluator::tlSkipCache - s0 - ps); CH.push_back(cheap ? 1 : 0);
          ReportedSearchValues rv = bot->getRootValuesRequireSuccess();
          double ownWL = pla == P_WHITE ? rv.winLossValue : -rv.winLossValue;
          int pi = pla == P_BLACK ? 0 : 1;
          consecLow[pi] = ownWL < -0.90 ? consecLow[pi] + 1 : 0;
          if(consecLow[pi] >= 3 && nMoves >= 40) { hist.setWinnerByResignation(getOpp(pla)); resigned = true; break; }
          // self-play chooses the move without LCB (LCB still shapes the policy target)
          const bool lcbSave = bot->searchParams.useLcbForSelection;
          if(selfplay) bot->searchParams.useLcbForSelection = false;
          Loc loc = bot->getChosenMoveLoc();
          bot->searchParams.useLcbForSelection = lcbSave;
          if(loc == Board::NULL_LOC || !hist.isLegal(board, loc, pla)) throw StringError("bad move");
          {
            const NNOutput* rn = bot->getRootNode()->getNNOutput();
            double bnn = -(rn->whiteWinProb - rn->whiteLossProb);
            int pos = NNPos::locToPos(loc, board.x_size, rn->nnXLen, rn->nnYLen);
            float mx = 0; int psz = NNPos::getPolicySize(rn->nnXLen, rn->nnYLen);
            for(int q = 0; q < psz; q++) mx = std::max(mx, rn->policyProbs[q]);
            WL.push_back(std::round(-rv.winLossValue * 1e4) / 1e4); NV.push_back(std::round(bnn * 1e4) / 1e4);
            MV.push_back(locStr(loc, board));
            PP.push_back(std::round(std::max(0.0f, rn->policyProbs[pos]) * 1e4) / 1e4); PM.push_back(std::round(mx * 1e4) / 1e4);
          }
          bot->makeMove(loc, pla);
          hist.makeBoardMoveAssumeLegal(board, loc, pla, NULL);
          pla = getOpp(pla); nMoves++;
        }
        if(!hist.isGameFinished) hist.endAndScoreGameNow(board);
        json r;
        r["game"] = op.id; r["sgf"] = op.sgfPath; r["turn"] = op.turnIdx; r["mode"] = mode; r["reuse"] = reuse;
        r["winner"] = hist.winner == P_BLACK ? "B" : hist.winner == P_WHITE ? "W" : "-"; r["resigned"] = resigned;
        r["moves"] = nMoves; r["v0"] = V0; r["v1"] = V1; r["v2"] = V2; r["ext"] = EX; r["d"] = DS;
        r["mv"] = MV; r["wl"] = WL; r["nnv"] = NV; r["pp"] = PP; r["pmax"] = PM; r["nq"] = NQ; r["nh"] = NH; r["ns"] = NS; r["cheap"] = CH; r["selfplay"] = selfplay;
        int nd = ++nDone;
        { std::lock_guard<std::mutex> lock(om); out << r.dump() << endl; out.flush(); }
        logger.write(Global::strprintf("game %s done (%d): %d moves", op.id.c_str(), nd, nMoves));
      } catch(const std::exception& e) {
        logger.write("ERROR game " + op.id + ": " + e.what());
      }
    }
    delete bot; delete pb;
  };
  vector<std::thread> threads;
  for(int i = 0; i < numWorkers; i++) threads.push_back(std::thread(worker, i));
  for(auto& t : threads) t.join();
  logger.write(Global::strprintf("All done. evaluator totals: cache hits %llu, rows processed %llu",
    (unsigned long long)nnEval->numCacheHits(), (unsigned long long)nnEval->numRowsProcessed()));
  delete nnEval; NeuralNet::globalCleanup();
  return 0;
}
