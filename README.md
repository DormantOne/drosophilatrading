# Mycelium — Cognitive Market Lab

Deep KG-driven live crypto market lab with LLM cognitive fovea.

## Architecture

```
feed.py → analytics.py → executive.py → allocation
              ↕                ↑
         vectors.py ←→ kg.py ←→ llm.py (fovea)
              ↕          ↑
    trajectory_engine → nets.py (longevity)
         lenses.py       ↓
                     dreamer.py (dream-time)
```

**Autonomic layer** (runs always, no LLM needed):
- `feed.py` — CoinGecko top-30 live data + sparkline bootstrap
- `vectors.py` — 64-dim market fingerprints + cosine similarity search
- `kg.py` — Deep KG: multi-channel edges, adaptive routers, theories, multi-step reasoning queries
- `trajectory_engine.py` — Dual-window correlation fingerprints
- `lenses.py` — 4 lens transforms (momentum, stability, divergence, coherence)
- `nets.py` — 12 tiny evolutionary nets with **longevity tracking**
- `analytics.py` — Room weather + coin legends with **learned** properties
- `executive.py` — Blends all signals into per-coin allocation
- `dreamer.py` — Offline consolidation, contradiction resolution, theory formation

**Cognitive fovea** (activates when autonomic system is uncertain):
- `llm.py` — Multi-stage KG surfing, structured reasoning, dream-time cognition

## Key Design Principles

1. **KG is the intelligence layer.** Multi-channel edges, node routers, and vector-based similarity search replace what the LLM did in max demon.

2. **LLM as fovea, not brain.** Activates only when KG confidence is middling. Sees pre-digested KG context, never raw prices. Trust score tracks whether it adds alpha.

3. **Nothing pre-determined.** Coin roles, clusters, stability — all discovered from observation, not hardcoded labels.

4. **Net longevity is a first-class signal.** How long a net has been predictive matters as much as its current prediction. Longevity collapse = regime change warning.

5. **Theories are testable.** The dreamer forms hypotheses, the runtime tests them, and theories that fail get pruned.

6. **Lead-in phase.** System observes before it acts. 20 bars of learning before the KG has enough evidence to drive allocation.

## Run

```bash
export CG_DEMO_API_KEY="your-key"     # optional but recommended
export OLLAMA_URL="http://localhost:11434"  # for cognitive fovea
export OLLAMA_MODEL="gpt-oss:20b"

./run_local.sh
```

Open `http://127.0.0.1:5017`

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `CG_DEMO_API_KEY` | (empty) | CoinGecko API key |
| `OLLAMA_URL` | `http://localhost:11434` | Local LLM endpoint |
| `OLLAMA_MODEL` | `gpt-oss:20b` | Ollama model name |
| `DEMON_PORT` | `5017` | HTTP port |
| `FEED_SECONDS` | `75` | Feed poll interval |
| `SAMPLE_SECONDS` | `300` | Bar sampling interval |
| `DECISION_SECONDS` | `900` | Decision interval |
| `DREAM_SECONDS` | `1800` | Dream cycle interval |
| `LEADIN_BARS` | `20` | Bars before active allocation |

## API

- `GET /api/overview` — Full system state
- `POST /api/pulse` — Manual heartbeat
- `GET /api/biopsy` — Deep system introspection
- `GET /api/nets` — Net pool status + longevity
- `GET /api/theories` — Active theories
- `GET /api/foveal` — LLM fovea stats
- `GET /api/dream` — Dreamer status
- `POST /api/runner/start` — Start autonomous loop
- `POST /api/runner/stop` — Stop autonomous loop
