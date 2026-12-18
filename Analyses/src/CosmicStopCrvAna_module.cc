// Truth for the cosmic stopping stand (geom_common_extracted_v07.txt; analysis repo
// CosmicStopStand).
//
// The stop target is the stand's CRV sectors (crvSectors, every module of each) plus
// passive ElectronicRack boxes (rackBoxes, N of ElectronicRackBox_N: the stand's Al
// plates). With frame = true, a muon that ends in
// one of the CRV support structures (crs.supportStructure boxes: the stand's frame) is
// labelled too, but not counted as a target stop. The detector response (CRV, tracker,
// calorimeter digis and reco) is in the EventNtuple of the same events; this
// module writes the generator and Geant4 truth the ntuple does not carry, to
// be joined on (run, subrun, event):
//
//   TTree events    one entry per event (keep = all) or per event whose
//                   primary muon stops in the target or the frame (keep = stop)
//     gen_*         the generated muon: pdg, |p| [MeV/c], start [mm], direction
//     mu_*          the primary muon: start time (it carries the event's
//                   cosmicTimeOffset), end position, |p|, global time, stopping
//                   process, where it ended in the module (mu_region), the bar
//                   if inside one, and mu_tDecay = latest daughter start time
//                   (Mu2eG4 records an at-rest muon's end time from before the
//                   decay, so this is the decay or capture time)
//     mu_stop       1 if the muon ended inside the module by a decay or
//                   capture process, else 0
//     ele_*         its decay electron: the highest-|p| direct e-/e+ daughter
//                   (charge of the muon) from a decay or capture process with
//                   |p| >= minEleMomentum; ele_found = 0 if none
//     mu_in_*       the muon just before it enters the module: position, time and
//                   momentum at the last point of its MCTrajectory outside the
//                   module's bounding box grown by entryMargin (the start state for
//                   resampling the stop). mu_in_found = 1 if found, 0 if the muon
//                   never entered or started inside (the guns), -1 if the
//                   trajectory does not end where the SimParticle ends
//   TTree subruns   one entry per subrun: events, kept, G4 failures, livetime
//     mu_sector     CRV sector number of the box the muon ended in (mu_region
//                   0-3), else -1; mu_rack: the rack box number N (mu_region 4), else -1
//     mu_frame      index of the support structure the muon ended in (mu_region 5;
//                   frame_names in the geometry tree), else -1; mu_stopFrame = 1 if it
//                   ended there by a decay or capture process (mu_stop stays 0)
//   TTree geometry  one entry per job: every bar of the target, and its
//                   scintillator, absorber, Al sheet and rack boxes (bar_sector,
//                   box_sector, box_rack, box_frame as mu_sector, mu_rack, mu_frame); centres
//                   and half lengths in Mu2e coordinates (rack boxes need
//                   orientation "000"). det_origin_x/y/z: the detector (tracker)
//                   frame's origin in Mu2e coordinates, which EventNtuple
//                   positions are given in.
//
// mu_region: -1 outside the target, 0 scintillator layer, 1 absorber between
// layers, 2 Al sheet on the layer-0 side (strongback), 3 Al sheet on the last
// layer's side, 4 rack box, 5 support structure (frame = true; not part of the target).
// Positions are Mu2e coordinates [mm], times [ns].
// The entry state (mu_in_*) uses the bounding box of the whole target, without the frame.

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

#include "art/Framework/Core/EDAnalyzer.h"
#include "art/Framework/Core/ModuleMacros.h"
#include "art/Framework/Principal/Event.h"
#include "art/Framework/Principal/Handle.h"
#include "art/Framework/Principal/Run.h"
#include "art/Framework/Principal/SubRun.h"
#include "art/Framework/Services/Registry/ServiceHandle.h"
#include "art_root_io/TFileService.h"
#include "canvas/Utilities/InputTag.h"
#include "cetlib/map_vector.h"
#include "cetlib_except/exception.h"
#include "fhiclcpp/types/Atom.h"
#include "fhiclcpp/types/Sequence.h"

#include "CLHEP/Vector/ThreeVector.h"

#include "Offline/CosmicRayShieldGeom/inc/CRSScintillatorBar.hh"
#include "Offline/CosmicRayShieldGeom/inc/CosmicRayShield.hh"
#include "Offline/DataProducts/inc/PDGCode.hh"
#include "Offline/GeometryService/inc/GeomHandle.hh"
#include "Offline/GeometryService/inc/DetectorSystem.hh"
#include "Offline/MCDataProducts/inc/CosmicLivetime.hh"
#include "Offline/MCDataProducts/inc/GenParticle.hh"
#include "Offline/MCDataProducts/inc/MCTrajectoryCollection.hh"
#include "Offline/MCDataProducts/inc/ProcessCode.hh"
#include "Offline/MCDataProducts/inc/SimParticle.hh"
#include "Offline/MCDataProducts/inc/StatusG4.hh"
#include "Offline/ServicesGeom/inc/ElectronicRack.hh"

#include "TTree.h"

namespace mu2e {

  class CosmicStopCrvAna : public art::EDAnalyzer {
  public:
    struct Config {
      using Name    = fhicl::Name;
      using Comment = fhicl::Comment;
      fhicl::Atom<art::InputTag> g4Tag{ Name("g4Tag"), Comment("SimParticles and StatusG4"), "g4run" };
      fhicl::Atom<art::InputTag> genTag{ Name("genTag"), Comment("GenParticleCollection"), "generate" };
      fhicl::Atom<art::InputTag> livetimeTag{ Name("livetimeTag"), Comment("CosmicLivetime (subrun)"), "generate" };
      fhicl::Sequence<std::string> crvSectors{ Name("crvSectors"), Comment("CRV sectors of the stop target") };
      fhicl::Sequence<int> rackBoxes{ Name("rackBoxes"),
          Comment("ElectronicRack boxes (N of ElectronicRackBox_N) that are part of the stop target"), std::vector<int>{} };
      fhicl::Atom<bool> frame{ Name("frame"),
          Comment("Label muons that end in the CRV support structures (mu_region 5); not target stops"), false };
      fhicl::Atom<std::string> keep{ Name("keep"), Comment("Events written: all, or stop (target or frame stops)"), "all" };
      fhicl::Atom<double> minEleMomentum{ Name("minEleMomentum"),
          Comment("Minimum decay-electron |p| [MeV/c]"), 1. };
      fhicl::Atom<art::InputTag> mcTrajectoryTag{ Name("mcTrajectoryTag"),
          Comment("MCTrajectories for the muon's entry state (empty label: none)"), "g4run" };
      fhicl::Atom<double> entryMargin{ Name("entryMargin"),
          Comment("Entry state: last trajectory point outside the module box grown by this [mm]"), 50. };
    };
    using Parameters = art::EDAnalyzer::Table<Config>;

    explicit CosmicStopCrvAna(Parameters const& conf);

    void beginRun(art::Run const& run) override;
    void beginSubRun(art::SubRun const& sr) override;
    void endSubRun(art::SubRun const& sr) override;
    void analyze(art::Event const& event) override;

  private:
    struct Box {
      CLHEP::Hep3Vector center;
      std::array<double, 3> half;
      bool contains(CLHEP::Hep3Vector const& p) const {
        for ( int i = 0; i < 3; ++i ) if ( std::abs(p[i] - center[i]) > half[i] ) return false;
        return true;
      }
    };
    struct BarBox { Box box; int index, layer, counter, sector; };
    // kind: 0 scintillator layer, 1 absorber, 2 first sheet, 3 last sheet, 4 rack box
    struct TargetBox { Box box; int kind, sector, rack; };

    static bool isDecayOrCapture(ProcessCode const& cc);
    void readModule();
    TargetBox const* target(CLHEP::Hep3Vector const& p) const;
    int frame(CLHEP::Hep3Vector const& p) const;
    BarBox const* bar(CLHEP::Hep3Vector const& p) const;
    void fillMuon(SimParticle const& mu);
    void fillEntry(art::Event const& event, cet::map_vector_key key, SimParticle const& mu);

    Config conf_;
    bool keepAll_;
    bool moduleRead_ = false;

    std::vector<TargetBox> targets_;
    std::vector<Box> frames_;   // the support structures, indexed as frame_names
    std::vector<BarBox> bars_;
    Box entryBox_;          // target bounding box grown by entryMargin

    struct EventCols {
      int run = 0, subrun = 0, event = 0;
      int genPdg = 0;
      float genP = 0, genX = 0, genY = 0, genZ = 0, genUx = 0, genUy = 0, genUz = 0;
      int muFound = 0, muStop = 0, muRegion = -1, muBar = -1, muLayer = -1, muCounter = -1;
      int muSector = -1, muRack = -1, muFrame = -1, muStopFrame = 0;
      float muX = 0, muY = 0, muZ = 0, muPEnd = -1, muTStart = 0, muTEnd = 0, muTDecay = 0;
      std::string muEndProc;
      int eleFound = 0;
      float eleP = -1, eleUx = 0, eleUy = 0, eleUz = 0, eleT = 0;
      std::string eleProc;
      int muInFound = 0;
      float muInX = 0, muInY = 0, muInZ = 0, muInT = 0, muInPx = 0, muInPy = 0, muInPz = 0;
    } ev_;
    struct SubrunCols {
      int run = 0, subrun = 0;
      long long nEvents = 0, nKept = 0, nG4Bad = 0;
      double livetime = -1.;
    } sr_;
    struct GeomCols {
      std::vector<int> barIndex, barLayer, barCounter, barSector;
      std::vector<float> barX, barY, barZ, barHx, barHy, barHz;
      std::vector<int> boxKind;   // 0 scintillator layer, 1 absorber, 2 first sheet, 3 last sheet, 4 rack box
      std::vector<int> boxSector, boxRack, boxFrame;
      std::vector<std::string> frameNames;
      std::vector<float> boxX, boxY, boxZ, boxHx, boxHy, boxHz;
      float detOriginX = 0, detOriginY = 0, detOriginZ = 0;
    } geo_;

    TTree* eventsTree_   = nullptr;
    TTree* subrunsTree_  = nullptr;
    TTree* geometryTree_ = nullptr;
  };

  CosmicStopCrvAna::CosmicStopCrvAna(Parameters const& conf)
    : art::EDAnalyzer(conf), conf_(conf()) {
    if ( conf_.keep() != "all" && conf_.keep() != "stop" ) {
      throw cet::exception("CONFIG") << "CosmicStopCrvAna: keep = '" << conf_.keep() << "', must be all or stop\n";
    }
    keepAll_ = conf_.keep() == "all";

    art::ServiceHandle<art::TFileService> tfs;
    eventsTree_ = tfs->make<TTree>("events", "Cosmic stop in a CRV module: generator and G4 truth");
    eventsTree_->Branch("run",        &ev_.run);
    eventsTree_->Branch("subrun",     &ev_.subrun);
    eventsTree_->Branch("event",      &ev_.event);
    eventsTree_->Branch("gen_pdg",    &ev_.genPdg);
    eventsTree_->Branch("gen_p",      &ev_.genP);
    eventsTree_->Branch("gen_x",      &ev_.genX);
    eventsTree_->Branch("gen_y",      &ev_.genY);
    eventsTree_->Branch("gen_z",      &ev_.genZ);
    eventsTree_->Branch("gen_ux",     &ev_.genUx);
    eventsTree_->Branch("gen_uy",     &ev_.genUy);
    eventsTree_->Branch("gen_uz",     &ev_.genUz);
    eventsTree_->Branch("mu_found",   &ev_.muFound);
    eventsTree_->Branch("mu_stop",    &ev_.muStop);
    eventsTree_->Branch("mu_region",  &ev_.muRegion);
    eventsTree_->Branch("mu_bar",     &ev_.muBar);
    eventsTree_->Branch("mu_layer",   &ev_.muLayer);
    eventsTree_->Branch("mu_counter", &ev_.muCounter);
    eventsTree_->Branch("mu_sector",  &ev_.muSector);
    eventsTree_->Branch("mu_rack",    &ev_.muRack);
    eventsTree_->Branch("mu_frame",   &ev_.muFrame);
    eventsTree_->Branch("mu_stopFrame", &ev_.muStopFrame);
    eventsTree_->Branch("mu_x",       &ev_.muX);
    eventsTree_->Branch("mu_y",       &ev_.muY);
    eventsTree_->Branch("mu_z",       &ev_.muZ);
    eventsTree_->Branch("mu_pEnd",    &ev_.muPEnd);
    eventsTree_->Branch("mu_tStart",  &ev_.muTStart);
    eventsTree_->Branch("mu_tEnd",    &ev_.muTEnd);
    eventsTree_->Branch("mu_tDecay",  &ev_.muTDecay);
    eventsTree_->Branch("mu_endProc", &ev_.muEndProc);
    eventsTree_->Branch("ele_found",  &ev_.eleFound);
    eventsTree_->Branch("ele_p",      &ev_.eleP);
    eventsTree_->Branch("ele_ux",     &ev_.eleUx);
    eventsTree_->Branch("ele_uy",     &ev_.eleUy);
    eventsTree_->Branch("ele_uz",     &ev_.eleUz);
    eventsTree_->Branch("ele_t",      &ev_.eleT);
    eventsTree_->Branch("ele_proc",   &ev_.eleProc);
    eventsTree_->Branch("mu_in_found", &ev_.muInFound);
    eventsTree_->Branch("mu_in_x",    &ev_.muInX);
    eventsTree_->Branch("mu_in_y",    &ev_.muInY);
    eventsTree_->Branch("mu_in_z",    &ev_.muInZ);
    eventsTree_->Branch("mu_in_t",    &ev_.muInT);
    eventsTree_->Branch("mu_in_px",   &ev_.muInPx);
    eventsTree_->Branch("mu_in_py",   &ev_.muInPy);
    eventsTree_->Branch("mu_in_pz",   &ev_.muInPz);

    subrunsTree_ = tfs->make<TTree>("subruns", "Per-subrun event counters and livetime");
    subrunsTree_->Branch("run",        &sr_.run);
    subrunsTree_->Branch("subrun",     &sr_.subrun);
    subrunsTree_->Branch("n_events",   &sr_.nEvents);
    subrunsTree_->Branch("n_kept",     &sr_.nKept);
    subrunsTree_->Branch("n_g4bad",    &sr_.nG4Bad);
    subrunsTree_->Branch("livetime_s", &sr_.livetime);

    geometryTree_ = tfs->make<TTree>("geometry", "Stop module bars and boxes, Mu2e coordinates");
    geometryTree_->Branch("bar_index",   &geo_.barIndex);
    geometryTree_->Branch("bar_layer",   &geo_.barLayer);
    geometryTree_->Branch("bar_counter", &geo_.barCounter);
    geometryTree_->Branch("bar_sector",  &geo_.barSector);
    geometryTree_->Branch("bar_x",       &geo_.barX);
    geometryTree_->Branch("bar_y",       &geo_.barY);
    geometryTree_->Branch("bar_z",       &geo_.barZ);
    geometryTree_->Branch("bar_hx",      &geo_.barHx);
    geometryTree_->Branch("bar_hy",      &geo_.barHy);
    geometryTree_->Branch("bar_hz",      &geo_.barHz);
    geometryTree_->Branch("box_kind",    &geo_.boxKind);
    geometryTree_->Branch("box_sector",  &geo_.boxSector);
    geometryTree_->Branch("box_rack",    &geo_.boxRack);
    geometryTree_->Branch("box_frame",   &geo_.boxFrame);
    geometryTree_->Branch("frame_names", &geo_.frameNames);
    geometryTree_->Branch("box_x",       &geo_.boxX);
    geometryTree_->Branch("box_y",       &geo_.boxY);
    geometryTree_->Branch("box_z",       &geo_.boxZ);
    geometryTree_->Branch("box_hx",      &geo_.boxHx);
    geometryTree_->Branch("box_hy",      &geo_.boxHy);
    geometryTree_->Branch("box_hz",      &geo_.boxHz);
    geometryTree_->Branch("det_origin_x", &geo_.detOriginX);
    geometryTree_->Branch("det_origin_y", &geo_.detOriginY);
    geometryTree_->Branch("det_origin_z", &geo_.detOriginZ);
  }

  // Same process set as CosmicStopStandAna: DIO, muMinusCaptureAtRest and
  // every code whose name contains "Decay".
  bool CosmicStopCrvAna::isDecayOrCapture(ProcessCode const& cc) {
    if ( cc == ProcessCode::DIO || cc == ProcessCode::muMinusCaptureAtRest ) return true;
    return cc.name().find("Decay") != std::string::npos;
  }

  void CosmicStopCrvAna::readModule() {
    GeomHandle<CosmicRayShield> crs;
    auto const& shields = crs->getCRSScintillatorShields();
    if ( conf_.crvSectors().empty() ) {
      throw cet::exception("CONFIG") << "CosmicStopCrvAna: crvSectors is empty\n";
    }
    std::vector<CRSScintillatorShield const*> sectors;
    for ( auto const& sector : conf_.crvSectors() ) {
      std::string const name = "CRV_" + sector;
      auto const it = std::find_if(shields.begin(), shields.end(),
                                   [&](CRSScintillatorShield const& s) { return s.getName() == name; });
      if ( it == shields.end() ) {
        throw cet::exception("GEOM") << "CosmicStopCrvAna: no CRV sector " << name << " in the geometry\n";
      }
      sectors.push_back(&*it);
    }
    auto toBox = [&](CLHEP::Hep3Vector const& c, std::vector<double> const& h) {
      return Box{ c, { h[0], h[1], h[2] } };
    };
    auto addGeoBox = [&](int kind, Box const& b, int sector, int rack, int frame) {
      CLHEP::Hep3Vector const& c = b.center;
      geo_.boxKind.push_back(kind);
      geo_.boxSector.push_back(sector);
      geo_.boxRack.push_back(rack);
      geo_.boxFrame.push_back(frame);
      geo_.boxX.push_back(c.x()); geo_.boxY.push_back(c.y()); geo_.boxZ.push_back(c.z());
      geo_.boxHx.push_back(b.half[0]);   geo_.boxHy.push_back(b.half[1]);   geo_.boxHz.push_back(b.half[2]);
    };
    auto addBox = [&](int kind, Box const& b, int sector, int rack) {
      targets_.push_back({ b, kind, sector, rack });
      addGeoBox(kind, b, sector, rack, -1);
    };
    for ( auto const* s : sectors ) {
      int const isector = s->id();
      for ( int im = 0; im < s->nModules(); ++im ) {
        auto const& module = s->getModule(im);
        for ( auto const& layer : module.getLayers() ) {
          addBox(0, toBox(layer.getPosition(), layer.getHalfLengths()), isector, -1);
          for ( auto const& b : layer.getBars() ) {
            auto const& id = b->id();
            bars_.push_back({ toBox(b->getPosition(), b->getHalfLengths()),
                              static_cast<int>(b->index().asInt()), id.getLayerNumber(), id.getBarNumber(), isector });
            auto const& bb = bars_.back().box;
            CLHEP::Hep3Vector const& bc = b->getPosition();
            geo_.barIndex.push_back(bars_.back().index);
            geo_.barLayer.push_back(bars_.back().layer);
            geo_.barCounter.push_back(bars_.back().counter);
            geo_.barSector.push_back(isector);
            geo_.barX.push_back(bc.x()); geo_.barY.push_back(bc.y()); geo_.barZ.push_back(bc.z());
            geo_.barHx.push_back(bb.half[0]);   geo_.barHy.push_back(bb.half[1]);   geo_.barHz.push_back(bb.half[2]);
          }
        }
        for ( auto const& a : module.getAbsorberLayers() ) {
          addBox(1, toBox(a.getPosition(), a.getHalfLengths()), isector, -1);
        }
        auto const& sheets = module.getAluminumSheets();
        if ( sheets.size() == 2 ) {
          addBox(2, toBox(sheets[0].getPosition(), sheets[0].getHalfLengths()), isector, -1);
          addBox(3, toBox(sheets[1].getPosition(), sheets[1].getHalfLengths()), isector, -1);
        }
      }
    }
    if ( !conf_.rackBoxes().empty() ) {
      GeomHandle<ElectronicRack> racks;
      auto const& dims    = racks->getBoxDimensions();      // half lengths
      auto const& centers = racks->getCentersOfBoxes();
      auto const& orients = racks->getOrientations();
      for ( int n : conf_.rackBoxes() ) {
        if ( n < 1 || n > static_cast<int>(dims.size()) ) {
          throw cet::exception("GEOM") << "CosmicStopCrvAna: no ElectronicRackBox_" << n << " in the geometry\n";
        }
        if ( orients[n - 1] != "000" ) {
          throw cet::exception("GEOM") << "CosmicStopCrvAna: ElectronicRackBox_" << n << " has orientation "
                                       << orients[n - 1] << ", only 000 is supported\n";
        }
        addBox(4, toBox(centers[n - 1], dims[n - 1]), -1, n);
      }
    }
    if ( conf_.frame() ) {
      for ( auto const& ss : crs->getSupportStructures() ) {
        frames_.push_back(toBox(ss.getPosition(), ss.getHalfLengths()));
        geo_.frameNames.push_back(ss.getName());
        addGeoBox(5, frames_.back(), -1, -1, static_cast<int>(frames_.size()) - 1);
      }
    }
    // bounding box of the whole target (not the frame), grown by entryMargin
    CLHEP::Hep3Vector lo(1e12, 1e12, 1e12), hi(-1e12, -1e12, -1e12);
    for ( auto const& t : targets_ ) {
      for ( int i = 0; i < 3; ++i ) {
        lo[i] = std::min(lo[i], t.box.center[i] - t.box.half[i]);
        hi[i] = std::max(hi[i], t.box.center[i] + t.box.half[i]);
      }
    }
    double const m = conf_.entryMargin();
    entryBox_ = Box{ (lo + hi) / 2., { (hi.x() - lo.x()) / 2. + m, (hi.y() - lo.y()) / 2. + m,
                                       (hi.z() - lo.z()) / 2. + m } };

    GeomHandle<DetectorSystem> det;
    geo_.detOriginX = det->getOrigin().x();
    geo_.detOriginY = det->getOrigin().y();
    geo_.detOriginZ = det->getOrigin().z();

    geometryTree_->Fill();
    moduleRead_ = true;
  }

  // the boxes do not overlap; the kinds are tested in order 0-4, as before
  CosmicStopCrvAna::TargetBox const* CosmicStopCrvAna::target(CLHEP::Hep3Vector const& p) const {
    for ( int kind = 0; kind <= 4; ++kind ) {
      for ( auto const& t : targets_ ) if ( t.kind == kind && t.box.contains(p) ) return &t;
    }
    return nullptr;
  }

  int CosmicStopCrvAna::frame(CLHEP::Hep3Vector const& p) const {
    for ( std::size_t i = 0; i < frames_.size(); ++i ) if ( frames_[i].contains(p) ) return static_cast<int>(i);
    return -1;
  }

  CosmicStopCrvAna::BarBox const* CosmicStopCrvAna::bar(CLHEP::Hep3Vector const& p) const {
    for ( auto const& b : bars_ ) if ( b.box.contains(p) ) return &b;
    return nullptr;
  }

  void CosmicStopCrvAna::beginRun(art::Run const&) {
    if ( !moduleRead_ ) readModule();
  }

  void CosmicStopCrvAna::beginSubRun(art::SubRun const&) {
    sr_ = SubrunCols();
  }

  void CosmicStopCrvAna::endSubRun(art::SubRun const& sr) {
    sr_.run    = static_cast<int>(sr.run());
    sr_.subrun = static_cast<int>(sr.subRun());
    auto const lh = sr.getHandle<CosmicLivetime>(conf_.livetimeTag());
    sr_.livetime = lh.isValid() ? lh->liveTime() : -1.;
    subrunsTree_->Fill();
  }

  void CosmicStopCrvAna::fillMuon(SimParticle const& mu) {
    ev_.muFound = 1;
    CLHEP::Hep3Vector const end = mu.endPosition();
    ev_.muX = end.x(); ev_.muY = end.y(); ev_.muZ = end.z();
    ev_.muPEnd = mu.endMomentum().vect().mag();
    ev_.muTStart = mu.startGlobalTime();
    ev_.muTEnd = mu.endGlobalTime();
    ev_.muEndProc = mu.stoppingCode().name();
    if ( auto const* t = target(end) ) {
      ev_.muRegion = t->kind;
      ev_.muSector = t->sector;
      ev_.muRack   = t->rack;
    } else if ( int const f = frame(end); f >= 0 ) {
      ev_.muRegion = 5;
      ev_.muFrame  = f;
    }
    if ( auto const* b = bar(end) ) { ev_.muBar = b->index; ev_.muLayer = b->layer; ev_.muCounter = b->counter; }

    ev_.muTDecay = mu.endGlobalTime();
    for ( auto const& d : mu.daughters() ) ev_.muTDecay = std::max<float>(ev_.muTDecay, d->startGlobalTime());
    bool const atRest = isDecayOrCapture(mu.stoppingCode());
    ev_.muStop      = ( ev_.muRegion >= 0 && ev_.muRegion <= 4 && atRest ) ? 1 : 0;
    ev_.muStopFrame = ( ev_.muRegion == 5 && atRest ) ? 1 : 0;

    PDGCode::type const eleType = ( mu.pdgId() > 0 ) ? PDGCode::e_minus : PDGCode::e_plus;
    art::Ptr<SimParticle> best;
    for ( auto const& d : mu.daughters() ) {
      if ( d->pdgId() != eleType ) continue;
      if ( !isDecayOrCapture(d->creationCode()) ) continue;
      double const p = d->startMomentum().vect().mag();
      if ( p < conf_.minEleMomentum() ) continue;
      if ( best.isNull() || p > best->startMomentum().vect().mag() ) best = d;
    }
    if ( best.isNonnull() ) {
      CLHEP::Hep3Vector const p = best->startMomentum().vect();
      ev_.eleFound = 1;
      ev_.eleP  = p.mag();
      ev_.eleUx = p.unit().x(); ev_.eleUy = p.unit().y(); ev_.eleUz = p.unit().z();
      ev_.eleT  = best->startGlobalTime();
      ev_.eleProc = best->creationCode().name();
    }
  }

  void CosmicStopCrvAna::fillEntry(art::Event const& event, cet::map_vector_key key, SimParticle const& mu) {
    if ( conf_.mcTrajectoryTag().label().empty() ) return;
    auto const th = event.getHandle<MCTrajectoryCollection>(conf_.mcTrajectoryTag());
    if ( !th.isValid() ) return;
    MCTrajectory const* traj = nullptr;
    for ( auto const& [ptr, t] : *th ) {
      if ( ptr.key() == key.asUint() ) { traj = &t; break; }
    }
    if ( traj == nullptr || traj->points().size() < 2 ) return;
    auto const& pts = traj->points();
    // the trajectory and the SimParticle must agree on where the muon ends (same frame)
    if ( ( pts.back().pos() - mu.endPosition() ).mag() > 50. ) { ev_.muInFound = -1; return; }
    if ( entryBox_.contains(pts.front().pos()) ) return;          // started inside: the guns
    for ( std::size_t i = 1; i < pts.size(); ++i ) {
      if ( !entryBox_.contains(pts[i].pos()) ) continue;
      auto const& a = pts[i - 1];                                 // last point outside
      CLHEP::Hep3Vector const dir = ( pts[i].pos() - a.pos() ).unit();
      double const mass = mu.startMomentum().m();
      double const ke = a.kineticEnergy();
      double const p = std::sqrt(ke * (ke + 2. * mass));
      ev_.muInFound = 1;
      ev_.muInX = a.x(); ev_.muInY = a.y(); ev_.muInZ = a.z(); ev_.muInT = a.t();
      ev_.muInPx = p * dir.x(); ev_.muInPy = p * dir.y(); ev_.muInPz = p * dir.z();
      return;
    }
  }

  void CosmicStopCrvAna::analyze(art::Event const& event) {
    if ( !moduleRead_ ) readModule();
    ++sr_.nEvents;
    auto const& g4Status = *event.getValidHandle<StatusG4>(conf_.g4Tag());
    if ( g4Status.status() > 9 ) { ++sr_.nG4Bad; return; }

    ev_ = EventCols();
    ev_.run    = static_cast<int>(event.run());
    ev_.subrun = static_cast<int>(event.subRun());
    ev_.event  = static_cast<int>(event.event());

    auto const& gens = *event.getValidHandle<GenParticleCollection>(conf_.genTag());
    if ( !gens.empty() ) {
      auto const& g = gens.front();
      CLHEP::Hep3Vector const p = g.momentum().vect();
      ev_.genPdg = g.pdgId();
      ev_.genP = p.mag();
      ev_.genX = g.position().x(); ev_.genY = g.position().y(); ev_.genZ = g.position().z();
      ev_.genUx = p.unit().x(); ev_.genUy = p.unit().y(); ev_.genUz = p.unit().z();
    }

    // the primary muon: the SimParticle made from the generated muon
    for ( auto const& [key, sim] : *event.getValidHandle<SimParticleCollection>(conf_.g4Tag()) ) {
      if ( !sim.isPrimary() || std::abs(sim.pdgId()) != PDGCode::mu_minus || !sim.endDefined() ) continue;
      fillMuon(sim);
      fillEntry(event, key, sim);
      break;
    }

    if ( !keepAll_ && ev_.muStop == 0 && ev_.muStopFrame == 0 ) return;
    eventsTree_->Fill();
    ++sr_.nKept;
  }

}  // end namespace mu2e

DEFINE_ART_MODULE(mu2e::CosmicStopCrvAna)
