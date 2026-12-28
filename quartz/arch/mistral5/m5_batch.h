// Two independent rows on the verifier's grid. Included in namespace m5.
#pragma once
#pragma clang fp contract(off)

// The mid-chunk snapshot buffers, from the first request's enter to the
// batch's end: the second prefill takes no such snapshot. GDP state and
// history hold the first request. The WY tails hold its page table and
// the pair's scratch, even without MTP.
struct batch_storage {
    ref_layer layers[NLA];
    int pages[(1<<20)/PAGE];
    cycle_control control[2];
    verify_suffix suffix;
    alignas(16) float hidden[D], next[2*D], logits[2*LOCAL_VOCAB];
    float2 candidates[2][sampling::count];
};
static_assert(sizeof(batch_storage) <= GDP_LAYERS*sizeof(gdp_tail));
// A tick uses one untraced cycle row. Even the smallest prefill
// allocation has eight activation rows before the live WY tails.
static_assert(sizeof(cycle_activations) <= 8*sizeof(activations));

inline batch_storage * batch_view(engine_card & k) {
    return reinterpret_cast<batch_storage *>(k.mid_tails);
}

__global__ void __launch_bounds__(CYCLE_THREADS, 2)
m5_batch(cycle_args a, batch_storage * s, int id, int pos) {
    __shared__ cycle_row row;
    __shared__ cycle_shared<2> sh;
    if (!threadIdx.x) row = a.row;
    __syncthreads();
    verify_storage v{};
    v.hidden = s->next;
    v.suffix = &s->suffix;
    // The pair has no cycle report. Keep its barriers free of profiling overhead.
    cycle_grid<2, false> g{a, row, sh, a.pos*BARRIER_STRIDE, a.ticket, false, v};
    g.embed(a.id, id);
    for (int i = 0; i < NL; ++i) g.block<true>(i, s->layers+i, pos);
    g.head();
}

struct batch_stream : qz_bstream {
    bool staged = false;
    std::vector<int> tab;

    float * state(engine_card & k) const { return staged ? k.mid_state[0] : k.state[0]; }
    float * history(engine_card & k) const { return staged ? k.mid_history[0] : k.history[0]; }
    float * hidden(engine_card & k) const { return staged ? batch_view(k)->hidden : k.mtp_hidden; }
    int * pages(engine_card & k) const { return staged ? batch_view(k)->pages : k.pages; }

    void stage(engine_card & k) {
        auto * s = batch_view(k);
        ref_layer layers[NLA];
        int slot = 0;
        for (int i = 0; i < NLA; ++i) {
            auto & dst = layers[i];
            dst = k.layers[i];
            if (dst.state) {
                dst.state = k.mid_state[slot];
                dst.history = k.mid_history[slot++];
            } else dst.cache.pages = s->pages;
        }
        ref_check(hipMemcpy(s->layers, layers, sizeof(layers), hipMemcpyHostToDevice), "stage layers");
        ref_check(hipMemcpy(s->pages, tab.data(), tab.size()*sizeof(int), hipMemcpyHostToDevice), "stage pages");
        ref_check(hipMemset(s->control, 0, sizeof(s->control)), "reset batch ticks");
        ref_check(hipMemcpy(state(k), k.state, GDP_LAYERS*sizeof(*k.state), hipMemcpyDeviceToDevice), "stage state");
        ref_check(hipMemcpy(history(k), k.history, GDP_LAYERS*sizeof(*k.history), hipMemcpyDeviceToDevice), "stage history");
        if (k.mtp_hidden) copy_hidden(hidden(k), k.mtp_hidden);
    }

    // Same blob order as store_init. A decode claim has no unfinished WY group.
    void save(engine_card & k, void * dst) const {
        auto * p = static_cast<unsigned char *>(dst);
        auto copy = [&](const void * src, size_t n) {
            ref_check(hipMemcpy(p, src, n, hipMemcpyDeviceToHost), "park batch");
            p += n;
        };
        copy(state(k), GDP_LAYERS*sizeof(*k.state));
        copy(history(k), GDP_LAYERS*sizeof(*k.history));
        memset(p, 0, GDP_LAYERS*sizeof(*k.tails));
        p += GDP_LAYERS*sizeof(*k.tails);
        *p++ = context::decode_claim;
        if (k.mtp_hidden) copy(hidden(k), D*sizeof(float));
    }
};

// The staged row sets the barrier generation during ticks, the live
// row during pairs. Each starts with fresh controls. Tickets span all
// launches and NextN advances the engine's own seed barrier throughout.
struct batch_step {
    ref_engine & e;
    batch_stream * b[2]{}; // live, staged
    std::unique_ptr<sampling> draws[2]{};
    int blocks[QZ_NC]{};

    void run(int32_t * picks, int solo = -1) {
        const bool pair = solo < 0;
        const int first = pair ? 0 : solo, end = pair ? 2 : solo+1;
        const bool all_sampled = draws[first] && (!pair || draws[1]);
        sampling::topk_row rows[2];
        // Both rows join heads together. Only the index merges are per chat.
        unsigned sends = TARGET_SENDS;
        for (int t = first; t < end; ++t) if (index_split(b[t]->pos)) sends += MQA_LAYERS;
        for (int c = 0; c < QZ_NC; ++c) {
            auto & k = e.card[c];
            k.on();
            auto * s = batch_view(k);
            auto a = cycle_arguments(e, c, b[first]->anchor, b[first]->pos, false, all_sampled);
            a.control = s->control;
            a.row.logits = s->logits;
            if (pair) {
                m5_batch<<<blocks[c],CYCLE_THREADS>>>(a, s, b[1]->anchor, b[1]->pos);
            } else {
                if (solo) a.layers = s->layers;
                m5_cycle<<<k.cycle_blocks,CYCLE_THREADS>>>(a);
            }
            ref_check(hipGetLastError(), "batch cycle");
            // A tick or a solo check always writes logit row zero.
            for (int t = first; t < end; ++t) if (draws[t]) {
                const int row = t-first;
                rows[t].launch(c, s->logits+row*LOCAL_VOCAB, s->candidates[row]);
            }
        }
        e.link.ticket += sends;
        cycle_control out[QZ_NC][2];
        for (int c = 0; c < QZ_NC; ++c) {
            auto & k = e.card[c];
            k.on();
            auto * s = batch_view(k);
            ref_check(hipMemcpy(out[c], s->control, sizeof(out[c]), hipMemcpyDeviceToHost), "batch results");
            for (int t = first; t < end; ++t) {
                const auto & r = out[c][t-first].result;
                const bool bad_winner = !draws[t] && (unsigned(r.winner.id) >= VOCAB ||
                    memcmp(&r.winner, &out[0][t-first].result.winner, sizeof(ref_choice)));
                if (r.error[1] || r.ticket != e.link.ticket || r.barriers >= BARRIER_STRIDE || bad_winner)
                    throw std::runtime_error("invalid batch exchange or winner on card " + std::to_string(c) +
                                             " row " + std::to_string(t));
            }
        }
        for (int t = first; t < end; ++t)
            picks[t] = draws[t] ? draws[t]->finish(e, b[t]->pos+1, rows[t]) : out[0][t-first].result.winner.id;
        if (!e.mtp) return;
        for (int c = 0; c < QZ_NC; ++c) {
            auto & k = e.card[c];
            k.on();
            auto * s = batch_view(k);
            for (int t = first; t < end; ++t) {
                auto a = cycle_arguments(e, c, b[t]->anchor, b[t]->pos, false, false);
                if (t) a.layers = s->layers;
                a.control += VERIFY_ROWS+1;
                m5_advance_nextn<<<k.seed_blocks,CYCLE_THREADS>>>(a, verify_buffers(k), k.nextn, b[t]->hidden(k),
                    pair ? s->next+t*D : k.cycle_rows->xn, false, e.seed_bar + 4*(t-first));
                ref_check(hipGetLastError(), "batch NextN");
            }
        }
        e.seed_bar += 4*(end-first);
    }
};

// Save only the rows written by this step, including the split KV and
// the replicated index. Rewind them too so a missed store cannot pass.
struct batch_check : cycle_check {
    using planes = std::vector<bytes>;
    planes before[2][QZ_NC], after[2][QZ_NC];

    void check(batch_step & step, int32_t * picks) {
        auto visit = [&](int t, int c, auto plane) {
            auto & k = step.e.card[c];
            auto & b = *step.b[t];
            k.on();
            pos = b.pos;
            plane(NL, "state", b.state(k), GDP_LAYERS*sizeof(*k.state));
            plane(NL, "history", b.history(k), GDP_LAYERS*sizeof(*k.history));
            if (step.e.mtp) plane(NL, "hidden", b.hidden(k), D*sizeof(float));
            const int at = b.tab.at(pos/PAGE)*PAGE + pos%PAGE;
            for (int i = 0; i < NL+step.e.mtp; ++i) {
                auto & kv = k.layers[i].cache;
                if (!kv.key) continue;
                plane(i, "index", kv.index[at], sizeof(*kv.index));
                if (!kv.owns(pos)) continue;
                plane(i, "key", kv.key[at/KV_NC], sizeof(*kv.key));
                plane(i, "value", kv.value[at/KV_NC], sizeof(*kv.value));
            }
        };
        auto capture = [&](int t, int c, planes & dst) {
            visit(t, c, [&](int, const char *, void * p, size_t n) { dst.push_back(read(p, n)); });
        };
        auto clear = [&] {
            for (auto & k : step.e.card) {
                k.on();
                auto * s = batch_view(k);
                ref_check(hipMemset(s->control, 0, sizeof(s->control)), "reset batch check");
                ref_check(hipMemset(s->logits, 0xff, sizeof(s->logits)), "poison batch logits");
            }
        };
        int32_t expected[2];
        bytes ties[QZ_NC];
        for (auto & k : step.e.card) {
            k.on();
            ties[k.rank] = read(k.ties, NL*sizeof(*k.ties));
        }
        for (int t : {0,1}) for (int c = 0; c < QZ_NC; ++c) capture(t, c, before[t][c]);
        for (int t : {0,1}) {
            clear();
            step.run(expected, t);
            for (int c = 0; c < QZ_NC; ++c) {
                auto & f = after[t][c];
                capture(t, c, f);
                f.push_back(read(batch_view(step.e.card[c])->logits, LOCAL_VOCAB*sizeof(float)));
            }
        }
        for (int t : {0,1}) for (int c = 0; c < QZ_NC; ++c) {
            int j = 0;
            visit(t, c, [&](int, const char *, void * p, size_t) { restore(p, before[t][c][j++]); });
            if (!t) restore(step.e.card[c].ties, ties[c]);
        }
        clear();
        step.run(picks);
        for (int t : {0,1}) for (int c = 0; c < QZ_NC; ++c) {
            int j = 0;
            auto match = [&](int i, const char * name, void * p, size_t n) {
                const std::string label = "batch row " + std::to_string(t) + " " + name;
                compare(i, c, label.c_str(), p, after[t][c][j++].data(), n, true);
            };
            visit(t, c, match);
            match(NL, "logits", batch_view(step.e.card[c])->logits+t*LOCAL_VOCAB, LOCAL_VOCAB*sizeof(float));
            if (expected[t] != picks[t]) throw std::runtime_error("batch MSCHK winner at " + std::to_string(pos));
        }
    }
};

// Include room() in the check. The prefill owns all live blobs and
// the engine page table, even when the staged row needs a private page.
inline bool context::prefill_tick(int pos) {
    e.sync(); // drain prefill and snapshot copies before reusing the arena
    // The local NextN updates and the next piece use the same default streams.
    if (!qz_env_on("QZ_M5_MSCHK")) return batch_tick();
    cycle_check check;
    check.pos = pos;
    const char * names[] = {"tick state", "tick history", "tick tails", "tick carry", "tick hidden"};
    std::vector<cycle_check::bytes> before[QZ_NC];
    const auto tab = seq.tab;
    for (auto & k : e.card) {
        k.on();
        for (const auto & blob : prefix.blobs)
            before[k.rank].push_back(check.read(blob.live[k.rank], blob.bytes));
        check.compare(NL, k.rank, "before tick pages", k.pages, tab.data(), tab.size()*sizeof(int), true);
    }
    const bool ran = batch_tick();
    if (seq.tab != tab) throw std::runtime_error("MSCHK tick changed live KV map at " + std::to_string(pos));
    for (auto & k : e.card) {
        k.on();
        for (size_t j = 0; j < prefix.blobs.size(); ++j) {
            const auto & blob = prefix.blobs[j];
            check.compare(NL, k.rank, names[j], blob.live[k.rank], before[k.rank][j].data(), blob.bytes, true);
        }
        check.compare(NL, k.rank, "tick pages", k.pages, tab.data(), tab.size()*sizeof(int), true);
    }
    return ran;
}

inline void context::decode_batch(qz_req * const * rs, int n) {
    std::vector<batch_stream> streams;
    qz_batch_ops<batch_stream> ops;
    const bool check = qz_env_on("QZ_M5_MSCHK");
    batch_step step{e};
    auto both = [&] { return step.b[0] && !step.b[0]->end && !step.b[1]->end; };
    int held = 0;
    bool full = false;
    ops.no_pages = [&] { return full; };
    // Keep the prompt end and shared head in their pinned slots until
    // leave. The live state has already consumed the last prompt row,
    // and a resume's deepest slot can be inside the generated answer.
    // An early park would also share the stream's writable KV page.
    using slot = qz_pcache::slot;
    std::vector<slot> points[2];
    auto keep = [&](batch_stream & b) {
        auto & saved = points[b.staged];
        const int end = b.r->n_prompt0-1;
        for (auto it = prefix.slots.begin(); it != prefix.slots.end();) {
            if (it->pos > 0 && (it->pos == end || (it->pos == prefix.head && it->pos < end))) {
                saved.push_back(std::move(*it));
                it = prefix.slots.erase(it);
            } else ++it;
        }
    };
    // The first stream owns the suffix now. Keep the common prefix
    // resident for the second enter, including any reserved snapshots
    // it can reuse. The two streams may outlive each other.
    auto share = [&](const qz_req & r) {
        const int common = std::mismatch(prefix.keys.begin(), prefix.keys.end(),
                                         r.prompt.begin(), r.prompt.end()).first - prefix.keys.begin();
        prefix.keys.resize(common);
        prefix.forget_past(common-1);
        for (const auto & sn : points[1]) if (sn.pos < common) {
            prefix.settle();
            auto * dst = prefix.pick(sn.pos);
            seq.parallel_cards([&](int c) {
                for (size_t j = 0; j < prefix.blobs.size(); ++j)
                    memcpy(dst->host[c][j], sn.host[c][j], prefix.blobs[j].bytes);
            });
            dst->pos = sn.pos;
            dst->owner = sn.owner;
            dst->use = ++prefix.clock;
        }
    };
    auto check_grid = [](int blocks) {
        if (blocks <= (CHANNELS+CYCLE_THREADS-1)/CYCLE_THREADS)
            throw std::runtime_error("batch grid too small for GDP");
    };
    ops.enter = [&](batch_stream & b, int j) {
        auto & r = *b.r;
        // Leave the second request queued if its prompt cannot fit
        // alongside the first. Never emit anything before that decision.
        full = held + page_count(r.n_prompt+1) > seq.npg;
        // A host restore at an earlier snapshot loads the entry through
        // its claim, even when the new prompt uses only the shared head.
        if (held) for (const auto & x : seq.entries) {
            if (!x.vpg.empty() || held+x.pg1 < seq.npg) continue;
            const int pos = x.pos3 >= 0 ? x.pos3 : x.pos2;
            if (pos >= 0 && pos < int(r.prompt.size()) &&
                std::equal(x.keys.begin(), x.keys.begin()+pos+1, r.prompt.begin())) full = true;
        }
        if (full) return false;
        if (paired && paired->end) batch_tick(); // complete a stream that ended on its first pick
        if (paired) share(r);
        // Our prefill picks the first token, even on a resume. Use the
        // scheduler's generate callback to pass the request's sampler.
        r.rc = sched.generate(r);
        // A disconnected joiner still owns its last completed chunk.
        if (!r.rc && r.st.stop == 2 && res.req == r.id) {
            auto * sn = prefix.match(prefix.keys, int(prefix.keys.size()));
            if (sn && sn->pos > 0) {
                prefix.settle();
                seq.cur_req = r.id;
                seq.cur_pf = false;
                seq.min_rows = 1;
                seq.save_slot(prefix.keys, prefix.owner, qz_seq_store::HINT_ABORT, 0, *sn, prefix.blobs);
            }
        }
        if (r.rc || r.st.stop) { b.stop = r.st.stop; return false; }
        b.n_cached = r.st.n_cached;
        b.pos = r.n_prompt;
        b.anchor = first_token;
        b.staged = j == 0;
        keep(b);
        step.draws[b.staged] = std::move(first_draws);
        b.tab = seq.tab;
        for (int p : b.tab) if (p >= 0) { ++seq.ref[p]; ++held; }
        if (b.staged) for (auto & k : e.card) {
            k.on();
            if (!k.cycle_blocks) k.cycle_blocks = resident_blocks(k, m5_cycle);
            check_grid(k.cycle_blocks);
            if (e.mtp && !k.seed_blocks) k.seed_blocks = resident_blocks(k, m5_advance_nextn);
            b.stage(k);
        }
        if (b.staged) paired = &b;
        step.b[b.staged] = &b;
        if (aborted || r.abort) { b.end = true; b.stop = 2; return true; }
        ++b.rows;
        qz_bemit(b, &b.anchor, 1);
        return true;
    };
    ops.begin = [&] {
        if (!held) return;
        if (failed) throw std::runtime_error("batch prefill failed");
        e.sync(); // finish even an aborted enter before releasing its pages
        seq.release_live(0);
        prefix.drop();
        res = {};
        if (!both()) return;
        for (auto & k : e.card) {
            k.on();
            step.blocks[k.rank] = resident_blocks(k, m5_batch);
            check_grid(step.blocks[k.rank]);
            auto * s = batch_view(k);
            ref_check(hipMemset(s->control, 0, sizeof(s->control)), "reset batch");
        }
    };
    ops.room = [&](batch_stream & b) {
        if (!batch_tick && !both()) return true;
        // The claim after a pick must also be mapped. A prompt snapshot
        // taken during the other enter may still share the page we write.
        const int lp = b.pos/PAGE, last = (b.pos+1)/PAGE;
        const int p = b.tab[lp];
        const bool shared = seq.ref[p] > 1;
        if (!shared && b.tab[last] >= 0) return true;
        // Borrow ensure without committing. The prefill's references
        // stay held and its device map stays bound throughout a tick.
        const bool dirty = seq.dirty;
        seq.tab.swap(b.tab);
        bool ok = seq.ensure(b.pos, b.pos+1);
        // As in map_rows, eviction can leave the page private without freeing one.
        if (!ok && shared && seq.tab[lp] == p && seq.ref[p] == 1) ok = seq.ensure(b.pos, b.pos+1);
        seq.tab.swap(b.tab);
        seq.dirty = dirty;
        if (!ok) { b.r->nb = true; return false; }
        for (auto & k : e.card) {
            k.on();
            ref_check(hipMemcpy(b.pages(k)+lp, b.tab.data()+lp, (last-lp+1)*sizeof(int), hipMemcpyHostToDevice),
                      "grow batch");
        }
        return true;
    };
    ops.round = [&](std::vector<batch_stream *> & running) {
        if (failed) throw std::runtime_error("engine failed between batch rounds");
        int32_t picks[2];
        if (running.size() == 1) step.run(picks, 1);
        else if (check) batch_check{}.check(step, picks);
        else step.run(picks);
        for (auto * b : running) {
            b->anchor = picks[b->staged];
            ++b->pos;
            ++b->rounds;
            if (aborted || b->r->abort) { b->end = true; b->stop = 2; continue; }
            ++b->rows;
            qz_bemit(*b, &b->anchor, 1);
        }
    };
    ops.swap = [](int, int) {}; // the physical rows stay put
    ops.leave = [&](batch_stream & b) {
        auto & r = *b.r;
        if (b.hand) {
            if (failed) throw std::runtime_error("engine failed before batch hand-off");
            // Keep the last stream resident with the solo decode-end
            // snapshot. Its continuation feeds the last emitted ID once.
            seq.tab.swap(b.tab);
            seq.dirty = true;
            seq.live_rows = b.pos;
            if (b.staged) for (auto & k : e.card) {
                k.on();
                ref_check(hipMemcpy(k.state, b.state(k), GDP_LAYERS*sizeof(*k.state), hipMemcpyDeviceToDevice), "adopt state");
                ref_check(hipMemcpy(k.history, b.history(k), GDP_LAYERS*sizeof(*k.history), hipMemcpyDeviceToDevice), "adopt history");
                if (e.mtp) copy_hidden(k.mtp_hidden, b.hidden(k));
            }
            prefix.keys.assign(r.prompt.begin(), r.prompt.end());
            prefix.owner = r.owner.empty() ? qz_pcache::owner_of(prefix.keys, e.message_start)
                                           : qz_pcache::owner_hash(r.owner.data(), r.owner.size());
            prefix.keys.insert(prefix.keys.end(), b.gen.begin(), b.gen.end());
            set_carry(decode_claim);
            prefix.take(b.pos);
            res = {true, true, r.id, b.pos};
            return;
        }
        // An abort inside enter or round leaves one pick unreported.
        // It keys the advanced state, but must not count as emitted.
        const bool pending = b.stop == 2 && b.pos == r.n_prompt + int(b.gen.size());
        if (pending) b.gen.push_back(b.anchor);
        const int claim = r.n_prompt + int(b.gen.size()) + (b.stop == 1) - 1;
        const bool saved = qz_seq_park(seq, swap_hk, r.prompt, r.owner, r.id, b.gen, b.stop, b.stop_id,
                                       claim == b.pos, b.tab,
                                       [&](int c, void * dst) { b.save(e.card[c], dst); });
        if (pending) b.gen.pop_back();
        if (saved) {
            // insert appends the park. Its block already has room for
            // both points, in the same blob order as store_init.
            auto & x = seq.entries.back();
            for (const auto & sn : points[b.staged]) {
                const bool end = sn.pos == r.n_prompt0-1;
                (end ? x.pos2 : x.pos3) = sn.pos;
                seq.parallel_cards([&](int c) {
                    auto p = static_cast<char *>(end ? seq.entry_blob2(x, c) : seq.entry_blob3(x, c));
                    for (size_t j = 0; j < prefix.blobs.size(); ++j) {
                        memcpy(p, sn.host[c][j], prefix.blobs[j].bytes);
                        p += prefix.blobs[j].bytes;
                    }
                });
            }
        }
        // A resume must be exact. Recomputing decode rows in prefill
        // can change the next pick at a near tie.
        if (!saved && b.stop == 5) {
            fprintf(stderr, "mistral5: cannot park request %d for resume\n", r.id);
            b.stop = -1;
        }
        for (int p : b.tab) seq.page_drop(p);
        b.tab.clear();
    };
    ops.restore = [] {};
    ops.tag = [&] {
        const int sampled = (step.draws[0] != nullptr) + (step.draws[1] != nullptr);
        return sampled ? "mistral5 " + std::to_string(sampled) + " sampled" : "mistral5 greedy";
    };
    batching = true;
    try {
        qz_batch_run(this, rs, n, streams, ops, [&] { return aborted.load(); });
    } catch (const std::exception & ex) {
        failed = true;
        enter_abort = nullptr;
        batch_tick = nullptr;
        fprintf(stderr, "mistral5: batch: %s\n", ex.what());
        for (int i = 0; i < n; ++i) {
            auto * b = i < int(streams.size()) ? &streams[i] : nullptr;
            if (b) for (int p : b->tab) seq.page_drop(p);
            if (b && b->done) { sched.batch_release(b->r); continue; }
            if ((b && b->requeued) || rs[i]->bend) continue;
            if (rs[i]->st.stop == 2 || (b && b->stop == 2)) { rs[i]->rc = 0; rs[i]->st.stop = 2; }
            else rs[i]->rc = rs[i]->st.stop = -1;
        }
    }
    // Return all buffers, including on failure. Only the hand-off's
    // slots still describe the live page table.
    for (int i : {0, 1}) for (auto & sn : points[i]) {
        if (!step.b[i] || !step.b[i]->hand) sn.pos = -1;
        prefix.slots.push_back(std::move(sn));
    }
    paired = nullptr;
    batching = false;
}
