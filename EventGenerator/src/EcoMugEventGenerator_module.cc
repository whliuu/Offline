// Cosmic muons from EcoMug (D. Pagano et al., NIM A 1014 (2021) 165732),
// one muon per event, for the cosmic stop stand study.
//
// EcoMug samples the sea-level muon flux on a generation surface. Two
// surfaces are supported:
//   targetSphere  every muon is aimed through a sphere around the region of
//                 interest (exact, normalised to pi*R^2 for any direction)
//   sky           a horizontal rectangle (x, z) at a fixed height
// With projectToSurface (default) the start point is then moved back along
// the muon direction to the top of the Mu2e envelope (above the dirt) or the
// world side it reaches first, so every muon crosses the real overburden,
// building and hatch, as CosmicDYB does.
//
// EcoMug works in its own frame (z up, metres, GeV/c). Mu2e (x, y up, z) maps
// to EcoMug (x, -z, y), a proper rotation.
//
// The subrun gets a CosmicLivetime: N / (EcoMug rate per unit area * area).
//
// EcoMug is GPL-3.0; see EventGenerator/EcoMug/README.mu2e.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "Offline/EventGenerator/EcoMug/EcoMug.h"

#include "CLHEP/Units/PhysicalConstants.h"
#include "CLHEP/Vector/LorentzVector.h"
#include "CLHEP/Vector/ThreeVector.h"

#include "art/Framework/Core/EDProducer.h"
#include "art/Framework/Principal/Event.h"
#include "art/Framework/Principal/SubRun.h"
#include "art/Framework/Services/Registry/ServiceHandle.h"
#include "cetlib_except/exception.h"
#include "fhiclcpp/types/Atom.h"
#include "fhiclcpp/types/Sequence.h"
#include "messagefacility/MessageLogger/MessageLogger.h"

#include "Offline/DataProducts/inc/PDGCode.hh"
#include "Offline/GeometryService/inc/GeomHandle.hh"
#include "Offline/GeometryService/inc/Mu2eEnvelope.hh"
#include "Offline/GeometryService/inc/WorldG4.hh"
#include "Offline/GlobalConstantsService/inc/GlobalConstantsHandle.hh"
#include "Offline/GlobalConstantsService/inc/ParticleDataList.hh"
#include "Offline/MCDataProducts/inc/CosmicLivetime.hh"
#include "Offline/MCDataProducts/inc/GenId.hh"
#include "Offline/MCDataProducts/inc/GenParticle.hh"
#include "Offline/SeedService/inc/SeedService.hh"

namespace mu2e {

  class EcoMugEventGenerator : public art::EDProducer {
  public:
    struct Config {
      using Name    = fhicl::Name;
      using Comment = fhicl::Comment;
      fhicl::Atom<std::string> generationSurface{ Name("generationSurface"),
          Comment("targetSphere or sky"), "targetSphere" };
      fhicl::Sequence<double, 3> targetCenter{ Name("targetCenter"),
          Comment("targetSphere: sphere centre in Mu2e coordinates [mm]"), {0., 0., 0.} };
      fhicl::Atom<double> targetRadius{ Name("targetRadius"),
          Comment("targetSphere: sphere radius [mm]"), 0. };
      fhicl::Sequence<double, 3> skyCenter{ Name("skyCenter"),
          Comment("sky: rectangle centre in Mu2e coordinates [mm]"), {0., 0., 0.} };
      fhicl::Sequence<double, 2> skySize{ Name("skySize"),
          Comment("sky: full lengths in Mu2e x and z [mm]"), {0., 0.} };
      fhicl::Atom<double> pMin{ Name("pMin"), Comment("Minimum muon momentum [MeV/c]"), 100. };
      fhicl::Atom<double> pMax{ Name("pMax"), Comment("Maximum muon momentum [MeV/c]"), 1.e6 };
      fhicl::Atom<double> thetaMinDeg{ Name("thetaMinDeg"), Comment("Minimum zenith angle [deg]"), 0. };
      fhicl::Atom<double> thetaMaxDeg{ Name("thetaMaxDeg"), Comment("Maximum zenith angle [deg]"), 90. };
      fhicl::Atom<double> horizontalRate{ Name("horizontalRate"),
          Comment("Muon rate through a horizontal surface, full range [Hz/m^2]"), 129. };
      fhicl::Atom<bool> projectToSurface{ Name("projectToSurface"),
          Comment("Move the start point back to the top of the Mu2e envelope or the world side"), true };
      fhicl::Atom<int> rateIntegrationPoints{ Name("rateIntegrationPoints"),
          Comment("MC points for the EcoMug rate integral used for the livetime"), 10000000 };
      fhicl::Atom<int> verbosity{ Name("verbosity"), 0 };
    };
    using Parameters = art::EDProducer::Table<Config>;

    explicit EcoMugEventGenerator(Parameters const& conf);

    void beginSubRun(art::SubRun& subrun) override;
    void produce(art::Event& event) override;
    void endSubRun(art::SubRun& subrun) override;

  private:
    // Mu2e (x, y, z) -> EcoMug (x, -z, y), and back
    static std::array<double, 3> toEcoMug(std::array<double, 3> const& v) { return { v[0], -v[2], v[1] }; }
    static CLHEP::Hep3Vector fromEcoMug(std::array<double, 3> const& v) { return { v[0], v[2], -v[1] }; }

    void readSurfaces();
    CLHEP::Hep3Vector projectBack(CLHEP::Hep3Vector const& pos, CLHEP::Hep3Vector const& dir) const;

    Config conf_;
    EcoMug gen_;
    double muMass_;
    double ratePerArea_ = 0.;      // Hz/m^2 of generation surface, from EcoMug
    double rateError_   = 0.;
    double area_        = 0.;      // m^2
    unsigned long long nSubRun_ = 0;

    // projection surfaces in Mu2e coordinates [mm], read at the first event:
    // WorldG4 exists only once g4run has begun its run
    bool surfacesRead_ = false;
    double yTop_ = 0.;
    double xMin_ = 0., xMax_ = 0., zMin_ = 0., zMax_ = 0.;
  };

  EcoMugEventGenerator::EcoMugEventGenerator(Parameters const& conf)
    : art::EDProducer{conf}, conf_(conf()),
      muMass_(GlobalConstantsHandle<ParticleDataList>()->particle(PDGCode::mu_minus).mass()) {
    produces<GenParticleCollection>();
    produces<CosmicLivetime, art::InSubRun>();

    if (conf_.pMin() <= 0. || conf_.pMax() <= conf_.pMin()) {
      throw cet::exception("CONFIG") << "EcoMugEventGenerator: need 0 < pMin < pMax, got "
                                     << conf_.pMin() << ", " << conf_.pMax() << " MeV/c\n";
    }
    if (conf_.thetaMinDeg() < 0. || conf_.thetaMaxDeg() > 90. || conf_.thetaMaxDeg() <= conf_.thetaMinDeg()) {
      throw cet::exception("CONFIG") << "EcoMugEventGenerator: need 0 <= thetaMinDeg < thetaMaxDeg <= 90\n";
    }

    // EcoMug uses metres and GeV/c
    double const mPerMm = 1.e-3;
    std::string const& surface = conf_.generationSurface();
    if (surface == "targetSphere") {
      if (conf_.targetRadius() <= 0.) {
        throw cet::exception("CONFIG") << "EcoMugEventGenerator: targetRadius must be > 0\n";
      }
      auto const& c = conf_.targetCenter();
      auto const e = toEcoMug({ c[0]*mPerMm, c[1]*mPerMm, c[2]*mPerMm });
      gen_.SetUseTargetSphere();
      gen_.SetTargetSphereRadius(conf_.targetRadius()*mPerMm);
      gen_.SetTargetSphereCenterPosition(e);
    } else if (surface == "sky") {
      auto const& s = conf_.skySize();
      if (s[0] <= 0. || s[1] <= 0.) {
        throw cet::exception("CONFIG") << "EcoMugEventGenerator: skySize must be > 0\n";
      }
      auto const& c = conf_.skyCenter();
      gen_.SetUseSky();
      // the sky rectangle spans EcoMug x and y, i.e. Mu2e x and z
      gen_.SetSkySize({ s[0]*mPerMm, s[1]*mPerMm });
      gen_.SetSkyCenterPosition(toEcoMug({ c[0]*mPerMm, c[1]*mPerMm, c[2]*mPerMm }));
    } else {
      throw cet::exception("CONFIG") << "EcoMugEventGenerator: unknown generationSurface '"
                                     << surface << "' (targetSphere or sky)\n";
    }

    double const deg = CLHEP::pi/180.;
    gen_.SetMinimumMomentum(conf_.pMin()*1.e-3);
    gen_.SetMaximumMomentum(conf_.pMax()*1.e-3);
    gen_.SetMinimumTheta(conf_.thetaMinDeg()*deg);
    gen_.SetMaximumTheta(conf_.thetaMaxDeg()*deg);
    gen_.SetHorizontalRate(conf_.horizontalRate());

    // EcoMug treats seed 0 as "seed from std::random_device"; never pass it
    auto const seed = static_cast<std::uint64_t>(art::ServiceHandle<SeedService>()->getSeed());
    gen_.SetSeed(seed == 0 ? 1 : seed);

    // the rate integral draws from a copy of the generator's stream, so it does
    // not shift the generated muons
    gen_.GetAverageGenRateAndError(ratePerArea_, rateError_, conf_.rateIntegrationPoints());
    area_ = gen_.GetGenSurfaceArea();

    mf::LogInfo("EcoMugEventGenerator")
      << "EcoMug " << EcoMugVersion << ": surface " << surface
      << ", p " << conf_.pMin() << "-" << conf_.pMax() << " MeV/c"
      << ", theta " << conf_.thetaMinDeg() << "-" << conf_.thetaMaxDeg() << " deg"
      << ", area " << area_ << " m2"
      << ", rate " << ratePerArea_*area_ << " +- " << rateError_*area_ << " Hz";
  }

  void EcoMugEventGenerator::readSurfaces() {
    GeomHandle<Mu2eEnvelope> env;
    GeomHandle<WorldG4> world;
    yTop_ = env->ymax();
    auto const& half = world->halfLengths();
    auto const& origin = world->mu2eOriginInWorld();
    xMin_ = -half[0] - origin.x();
    xMax_ =  half[0] - origin.x();
    zMin_ = -half[2] - origin.z();
    zMax_ =  half[2] - origin.z();
    surfacesRead_ = true;
  }

  void EcoMugEventGenerator::beginSubRun(art::SubRun&) {
    nSubRun_ = 0;
  }

  // Walk back from pos along -dir to the first of: the envelope top (y),
  // or the world side in x or z behind the muon.
  CLHEP::Hep3Vector EcoMugEventGenerator::projectBack(CLHEP::Hep3Vector const& pos,
                                                      CLHEP::Hep3Vector const& dir) const {
    double s = std::numeric_limits<double>::max();
    int coord = -1;
    double target = 0.;
    auto consider = [&](int i, double plane) {
      if (dir[i] == 0.) return;
      double const si = (pos[i] - plane)/dir[i];
      if (si >= 0. && si < s) { s = si; coord = i; target = plane; }
    };
    consider(1, yTop_);
    consider(0, dir.x() > 0. ? xMin_ : xMax_);
    consider(2, dir.z() > 0. ? zMin_ : zMax_);
    if (coord < 0) return pos;
    CLHEP::Hep3Vector out = pos - s*dir;
    out[coord] = target;   // remove rounding outside the world
    return out;
  }

  void EcoMugEventGenerator::produce(art::Event& event) {
    gen_.Generate();

    std::array<double, 3> p;
    gen_.GetGenerationMomentum(p);
    CLHEP::Hep3Vector const mom = fromEcoMug(p)*1.e3;               // MeV/c
    CLHEP::Hep3Vector pos = fromEcoMug(gen_.GetGenerationPosition())*1.e3;  // mm
    if (conf_.projectToSurface()) {
      if (!surfacesRead_) readSurfaces();
      pos = projectBack(pos, mom.unit());
    }

    auto const pdg = gen_.GetCharge() > 0 ? PDGCode::mu_plus : PDGCode::mu_minus;
    double const energy = std::sqrt(mom.mag2() + muMass_*muMass_);

    auto output = std::make_unique<GenParticleCollection>();
    output->emplace_back(pdg, GenId::cosmic, pos, CLHEP::HepLorentzVector(mom, energy), 0.);
    if (conf_.verbosity() > 1) {
      mf::LogInfo("EcoMugEventGenerator") << "pdg " << pdg << " p " << mom << " MeV/c at " << pos << " mm";
    }
    event.put(std::move(output));
    ++nSubRun_;
  }

  void EcoMugEventGenerator::endSubRun(art::SubRun& subrun) {
    double const rate = ratePerArea_*area_;
    float const livetime = rate > 0. ? nSubRun_/rate : 0.;
    auto lt = std::make_unique<CosmicLivetime>(nSubRun_, area_,
                                               conf_.pMin()*1.e-3, conf_.pMax()*1.e-3,
                                               conf_.horizontalRate(), livetime);
    mf::LogInfo("EcoMugEventGenerator") << "subrun " << subrun.id() << ": " << nSubRun_
                                        << " muons, livetime " << livetime << " s";
    subrun.put(std::move(lt), art::fullSubRun());
  }

} // namespace mu2e

DEFINE_ART_MODULE(mu2e::EcoMugEventGenerator)
