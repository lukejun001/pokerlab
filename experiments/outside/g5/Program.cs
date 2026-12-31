// A small bridge to G5 (github.com/Nemandza82/g5-poker-bot, MIT): reads one JSON line, answers with one.
// G5's own source is compiled in unchanged from external/g5/src; it is driven the way its competition client (G5.Acpc) does it.
//   {"op":"new","players":6,"hero":0,"stack":10000,"bb":100,"memory":1000,"seed":1}
//   {"op":"act","hand":7,"button":3,"stacks":[...],"hole":["As","Kd"],"steps":[["call",0,100],["raise",1,300],["fold",2,0],["board","7c","8d","2s"]]}
//   {"op":"end", the same with all steps and "hole":null, "won":[chips each player got from the pot]}
// Steps are always those of the whole hand; the ones already played are skipped. Amounts are what the player has put in over the whole hand.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text.Json;
using G5.Logic;
using G5.Logic.Estimators;

static class Bridge
{
    static BotGameState game;
    static OpponentModeling memory;
    static int hero, players, played;
    static long hand = long.MinValue;
    static bool open;

    static void Main()
    {
        var answers = new StreamWriter(Console.OpenStandardOutput()) { AutoFlush = true };
        Console.SetOut(TextWriter.Null); // G5 talks a lot
        NativeLibrary.SetDllImportResolver(typeof(Bridge).Assembly, (name, assembly, path) =>
            name == "DecisionMaking.dll" ? NativeLibrary.Load(Path.Combine(AppContext.BaseDirectory, "libdecisionmaking.so")) : IntPtr.Zero);
        string line;
        while ((line = Console.In.ReadLine()) != null)
        {
            object answer;
            try
            {
                using (var body = JsonDocument.Parse(line)) answer = Answer(body.RootElement);
            }
            catch (Exception e) { answer = new { error = e.GetType().Name + ": " + e.Message }; }
            answers.WriteLine(JsonSerializer.Serialize(answer));
        }
    }

    static object Answer(JsonElement q)
    {
        switch (q.GetProperty("op").GetString())
        {
            case "new": Sit(q); return new { ok = true };
            case "act": return Act(q);
            case "end": End(q); return new { ok = true };
            default: throw new ArgumentException("unknown op");
        }
    }

    static void Sit(JsonElement q)
    {
        players = q.GetProperty("players").GetInt32(); hero = q.GetProperty("hero").GetInt32();
        int stack = q.GetProperty("stack").GetInt32(), bb = q.GetProperty("bb").GetInt32();
        var type = players == 2 ? TableType.HeadsUp : TableType.SixMax;
        string file = players == 2 ? "full_stats_list_hu.bin" : "full_stats_list_6max.bin";
        memory = new OpponentModeling(Path.Combine(AppContext.BaseDirectory, file), type,
            new OpponentModeling.Options { recentHandsCount = q.GetProperty("memory").GetInt32() });
        // Its own generator is seeded by the clock; ours makes a run repeatable.
        typeof(OpponentModeling).GetField("_random", BindingFlags.NonPublic | BindingFlags.Instance).SetValue(memory, new Random(q.GetProperty("seed").GetInt32()));
        var names = Enumerable.Range(0, players).Select(i => "P" + i).ToArray();
        game = new BotGameState(names, Enumerable.Repeat(stack, players).ToArray(), hero, 0, bb, PokerClient.Acpc, type,
            new ModelingEstimator(memory, PokerClient.Acpc), randomlySampleActions: false, loadPreFlopCharts: false, rakeEnabled: false);
    }

    /// Bring G5 to where the hand stands.
    static void Follow(JsonElement q)
    {
        long id = q.GetProperty("hand").GetInt64();
        if (!open || id != hand)
        {
            if (open) throw new InvalidOperationException("hand " + hand + " was never finished");
            var stacks = q.GetProperty("stacks").EnumerateArray().Select(x => x.GetInt32()).ToArray();
            for (int i = 0; i < players; i++) game.getPlayers()[i].SetStackSize(stacks[i]);
            game.setButtonInd(q.GetProperty("button").GetInt32());
            game.startNewHand();
            hand = id; open = true; played = 0;
            var hole = q.GetProperty("hole");
            if (hole.ValueKind == JsonValueKind.Array) game.dealHoleCards(new Card(hole[0].GetString()), new Card(hole[1].GetString()));
        }
        var steps = q.GetProperty("steps");
        for (; played < steps.GetArrayLength(); played++)
        {
            var step = steps[played]; string kind = step[0].GetString();
            if (kind == "board")
            {
                game.goToNextStreet(step.EnumerateArray().Skip(1).Select(c => new Card(c.GetString())).ToList());
                continue;
            }
            int player = step[1].GetInt32(), total = step[2].GetInt32();
            if (game.getPlayerToActInd() != player)
                throw new InvalidOperationException("step " + played + ": player " + game.getPlayerToActInd() + " is to act, not " + player);
            if (kind == "fold") game.playerActs(ActionType.Fold, 0);
            else if (kind == "call") game.playerActs(ActionType.Call, 0);
            else if (kind == "raise") game.playerActs(ActionType.Raise, total - game.getPlayerToAct().MoneyInPot);
            else throw new ArgumentException("unknown step " + kind);
            if (game.getPlayers()[player].MoneyInPot != total)
                throw new InvalidOperationException("step " + played + ": " + game.getPlayers()[player].MoneyInPot + " chips in, not " + total);
        }
    }

    static object Act(JsonElement q)
    {
        Follow(q);
        int turn = game.getPlayerToActInd();
        if (turn != hero) throw new InvalidOperationException("player " + turn + " is to act, not the hero");
        int toCall = game.getAmountToCall(), pot = game.potSize(), stack = game.getPlayerToAct().Stack;
        var clock = Stopwatch.StartNew();
        var d = game.calculateHeroAction();
        string action = d.actionType == ActionType.Fold ? "fold"
            : d.actionType == ActionType.Check || d.actionType == ActionType.Call ? "call"
            : d.actionType == ActionType.Bet || d.actionType == ActionType.Raise || d.actionType == ActionType.AllIn ? "raise"
            : throw new InvalidOperationException("no decision: " + d.message);
        return new { action, by = d.byAmount, turn, to_call = toCall, pot, stack, ms = clock.Elapsed.TotalMilliseconds,
                     ev_call = Finite(d.checkCallEV), ev_raise = Finite(d.betRaiseEV) };
    }

    static double? Finite(float x) => float.IsFinite(x) ? x : (double?)null;

    static void End(JsonElement q)
    {
        Follow(q);
        game.finishHand(q.GetProperty("won").EnumerateArray().Select(x => x.GetInt32()).ToList());
        memory.addHand(game.getCurrentHand());
        open = false;
    }
}
