/********************************* 
 * Lab_Audio_Segment_Legacy Test *
 *********************************/

import { core, data, sound, util, visual, hardware } from './lib/psychojs-2022.2.4.js';
const { PsychoJS } = core;
const { TrialHandler, MultiStairHandler } = data;
const { Scheduler } = util;
//some handy aliases as in the psychopy scripts;
const { abs, sin, cos, PI: pi, sqrt } = Math;
const { round } = util;


// store info about the experiment session:
let expName = 'Lab_Audio_Segment_legacy';  // from the Builder filename that created this script
let expInfo = {
    'participant': '',
};

// Start code blocks for 'Before Experiment'
// init psychoJS:
const psychoJS = new PsychoJS({
  debug: true
});

// open window:
psychoJS.openWindow({
  fullscr: false,
  color: new util.Color([0,0,0]),
  units: 'height',
  waitBlanking: true
});
// schedule the experiment:
psychoJS.schedule(psychoJS.gui.DlgFromDict({
  dictionary: expInfo,
  title: expName
}));

const flowScheduler = new Scheduler(psychoJS);
const dialogCancelScheduler = new Scheduler(psychoJS);
psychoJS.scheduleCondition(function() { return (psychoJS.gui.dialogComponent.button === 'OK'); }, flowScheduler, dialogCancelScheduler);

// flowScheduler gets run if the participants presses OK
flowScheduler.add(updateInfo); // add timeStamp
flowScheduler.add(experimentInit);
const allLoopLoopScheduler = new Scheduler(psychoJS);
flowScheduler.add(allLoopLoopBegin(allLoopLoopScheduler));
flowScheduler.add(allLoopLoopScheduler);
flowScheduler.add(allLoopLoopEnd);
flowScheduler.add(quitPsychoJS, '', true);

// quit if user presses Cancel in dialog box:
dialogCancelScheduler.add(quitPsychoJS, '', false);

psychoJS.start({
  expName: expName,
  expInfo: expInfo,
  resources: [
  ]
});

psychoJS.experimentLogger.setLevel(core.Logger.ServerLevel.EXP);


var currentLoop;
var frameDur;
async function updateInfo() {
  currentLoop = psychoJS.experiment;  // right now there are no loops
  expInfo['date'] = util.MonotonicClock.getDateStr();  // add a simple timestamp
  expInfo['expName'] = expName;
  expInfo['psychopyVersion'] = '2022.2.4';
  expInfo['OS'] = window.navigator.platform;

  psychoJS.experiment.dataFileName = (("." + "/") + `data/sub-${expInfo["participant"]}/${expInfo["participant"]}_${expName}_${expInfo["date"]}`);

  // store frame rate of monitor if we can measure it successfully
  expInfo['frameRate'] = psychoJS.window.getActualFrameRate();
  if (typeof expInfo['frameRate'] !== 'undefined')
    frameDur = 1.0 / Math.round(expInfo['frameRate']);
  else
    frameDur = 1.0 / 60.0; // couldn't get a reliable measure so guess

  // add info from the URL:
  util.addInfoFromUrl(expInfo);
  
  return Scheduler.Event.NEXT;
}


var Intro_RoutineClock;
var Intro;
var Intro_key;
var Instruction_PracticeClock;
var practice_intro_text;
var practice_key;
var Practice_PlayClock;
var tr;
var Segment_key;
var practice_Stories;
var practice_Segment_key;
var practice_text;
var practice_note;
var button;
var Inst_of_AudioClock;
var instruction;
var key_resp_inst;
var Audio_PlayClock;
var Stories;
var text;
var note;
var button_2;
var EndClock;
var TY;
var end_key;
var globalClock;
var routineTimer;
async function experimentInit() {
  // Initialize components for Routine "Intro_Routine"
  Intro_RoutineClock = new util.Clock();
  Intro = new visual.TextStim({
    win: psychoJS.window,
    name: 'Intro',
    text: 'In the experiment, you will be asked to listen to a narrated story and to press SPACE on the keyboard whenever you feel that the action in the story changes from one “event” to the next.  Once you press, a "+" sign will appear on the screen, indicating that your keyboard input has been registered. Please do your best to listen attentively to the story in order to identify the transitions between events. Press SPACE to continue.',
    font: 'Open Sans',
    units: undefined, 
    pos: [0, 0], height: 0.03,  wrapWidth: undefined, ori: 0.0,
    languageStyle: 'LTR',
    color: new util.Color('white'),  opacity: undefined,
    depth: 0.0 
  });
  
  Intro_key = new core.Keyboard({psychoJS: psychoJS, clock: new util.Clock(), waitForStart: true});
  
  // Initialize components for Routine "Instruction_Practice"
  Instruction_PracticeClock = new util.Clock();
  practice_intro_text = new visual.TextStim({
    win: psychoJS.window,
    name: 'practice_intro_text',
    text: 'Now you are entering a practice round. A story of ~2 min will be played automatically on the next page. Press SPACE to continue when you are ready. ',
    font: 'Open Sans',
    units: undefined, 
    pos: [0, 0], height: 0.05,  wrapWidth: undefined, ori: 0.0,
    languageStyle: 'LTR',
    color: new util.Color('white'),  opacity: undefined,
    depth: 0.0 
  });
  
  practice_key = new core.Keyboard({psychoJS: psychoJS, clock: new util.Clock(), waitForStart: true});
  
  // Initialize components for Routine "Practice_Play"
  Practice_PlayClock = new util.Clock();
  // Run 'Begin Experiment' code from practice_code_control
  tr = 0;
  Segment_key = new core.Keyboard({psychoJS: psychoJS, clock: new util.Clock(), waitForStart: true}); 
  practice_Stories = new sound.Sound({
    win: psychoJS.window,
    value: 'A',
    secs: (- 1),
    });
  practice_Stories.setVolume(1.0);
  practice_Segment_key = new core.Keyboard({psychoJS: psychoJS, clock: new util.Clock(), waitForStart: true});
  
  practice_text = new visual.TextStim({
    win: psychoJS.window,
    name: 'practice_text',
    text: '',
    font: 'Open Sans',
    units: undefined, 
    pos: [0, 0], height: 0.06,  wrapWidth: undefined, ori: 0.0,
    languageStyle: 'LTR',
    color: new util.Color('white'),  opacity: undefined,
    depth: -3.0 
  });
  
  practice_note = new visual.TextStim({
    win: psychoJS.window,
    name: 'practice_note',
    text: 'Press SPACE when you perceive an event boundary',
    font: 'Open Sans',
    units: undefined, 
    pos: [0, (- 0.3)], height: 0.02,  wrapWidth: undefined, ori: 0.0,
    languageStyle: 'LTR',
    color: new util.Color('white'),  opacity: undefined,
    depth: -4.0 
  });
  
  button = new visual.ButtonStim({
    win: psychoJS.window,
    name: 'button',
    text: 'Skip',
    fillColor: 'darkgrey',
    borderColor: null,
    color: 'white',
    colorSpace: 'rgb',
    pos: [(- 0.3), 0.3],
    letterHeight: 0.01,
    size: [0.1, 0.05]
  });
  button.clock = new util.Clock();
  
  // Initialize components for Routine "Inst_of_Audio"
  Inst_of_AudioClock = new util.Clock();
  instruction = new visual.TextStim({
    win: psychoJS.window,
    name: 'instruction',
    text: 'Now you are entering an experimental round. A story of 10-15 min will be played automatically on the next page. Press SPACE to continue when you are ready. ',
    font: 'Open Sans',
    units: undefined, 
    pos: [0, 0], height: 0.05,  wrapWidth: undefined, ori: 0.0,
    languageStyle: 'LTR',
    color: new util.Color('white'),  opacity: undefined,
    depth: 0.0 
  });
  
  key_resp_inst = new core.Keyboard({psychoJS: psychoJS, clock: new util.Clock(), waitForStart: true});
  
  // Initialize components for Routine "Audio_Play"
  Audio_PlayClock = new util.Clock();
  Stories = new sound.Sound({
    win: psychoJS.window,
    value: 'A',
    secs: (- 1),
    });
  Stories.setVolume(1.0);
  // Run 'Begin Experiment' code from code_control
  tr = 0;
  
  Segment_key = new core.Keyboard({psychoJS: psychoJS, clock: new util.Clock(), waitForStart: true}); 
  Segment_key = new core.Keyboard({psychoJS: psychoJS, clock: new util.Clock(), waitForStart: true});
  
  text = new visual.TextStim({
    win: psychoJS.window,
    name: 'text',
    text: '',
    font: 'Open Sans',
    units: undefined, 
    pos: [0, 0], height: 0.06,  wrapWidth: undefined, ori: 0.0,
    languageStyle: 'LTR',
    color: new util.Color('white'),  opacity: undefined,
    depth: -3.0 
  });
  
  note = new visual.TextStim({
    win: psychoJS.window,
    name: 'note',
    text: 'Press SPACE when you perceive an event boundary',
    font: 'Open Sans',
    units: undefined, 
    pos: [0, (- 0.3)], height: 0.02,  wrapWidth: undefined, ori: 0.0,
    languageStyle: 'LTR',
    color: new util.Color('white'),  opacity: undefined,
    depth: -4.0 
  });
  
  button_2 = new visual.ButtonStim({
    win: psychoJS.window,
    name: 'button_2',
    text: 'Skip',
    fillColor: 'darkgrey',
    borderColor: null,
    color: 'white',
    colorSpace: 'rgb',
    pos: [(- 0.3), 0.3],
    letterHeight: 0.01,
    size: [0.1, 0.05]
  });
  button_2.clock = new util.Clock();
  
  // Initialize components for Routine "End"
  EndClock = new util.Clock();
  TY = new visual.TextStim({
    win: psychoJS.window,
    name: 'TY',
    text: 'Thank You Very Much!',
    font: 'Open Sans',
    units: undefined, 
    pos: [0, 0], height: 0.05,  wrapWidth: undefined, ori: 0.0,
    languageStyle: 'LTR',
    color: new util.Color('white'),  opacity: undefined,
    depth: 0.0 
  });
  
  end_key = new core.Keyboard({psychoJS: psychoJS, clock: new util.Clock(), waitForStart: true});
  
  // Create some handy timers
  globalClock = new util.Clock();  // to track the time since experiment started
  routineTimer = new util.CountdownTimer();  // to track time remaining of each (non-slip) routine
  
  return Scheduler.Event.NEXT;
}


var allLoop;
function allLoopLoopBegin(allLoopLoopScheduler, snapshot) {
  return async function() {
    TrialHandler.fromSnapshot(snapshot); // update internal variables (.thisN etc) of the loop
    
    // set up handler to look after randomisation of conditions etc
    allLoop = new TrialHandler({
      psychoJS: psychoJS,
      nReps: 1, method: TrialHandler.Method.RANDOM,
      extraInfo: expInfo, originPath: undefined,
      trialList: undefined,
      seed: undefined, name: 'allLoop'
    });
    psychoJS.experiment.addLoop(allLoop); // add the loop to the experiment
    currentLoop = allLoop;  // we're now the current loop
    
    // Schedule all the trials in the trialList:
    for (const thisAllLoop of allLoop) {
      snapshot = allLoop.getSnapshot();
      allLoopLoopScheduler.add(importConditions(snapshot));
      allLoopLoopScheduler.add(Intro_RoutineRoutineBegin(snapshot));
      allLoopLoopScheduler.add(Intro_RoutineRoutineEachFrame());
      allLoopLoopScheduler.add(Intro_RoutineRoutineEnd(snapshot));
      const practice_loopLoopScheduler = new Scheduler(psychoJS);
      allLoopLoopScheduler.add(practice_loopLoopBegin(practice_loopLoopScheduler, snapshot));
      allLoopLoopScheduler.add(practice_loopLoopScheduler);
      allLoopLoopScheduler.add(practice_loopLoopEnd);
      const audio_readLoopScheduler = new Scheduler(psychoJS);
      allLoopLoopScheduler.add(audio_readLoopBegin(audio_readLoopScheduler, snapshot));
      allLoopLoopScheduler.add(audio_readLoopScheduler);
      allLoopLoopScheduler.add(audio_readLoopEnd);
      allLoopLoopScheduler.add(EndRoutineBegin(snapshot));
      allLoopLoopScheduler.add(EndRoutineEachFrame());
      allLoopLoopScheduler.add(EndRoutineEnd(snapshot));
      allLoopLoopScheduler.add(allLoopLoopEndIteration(allLoopLoopScheduler, snapshot));
    }
    
    return Scheduler.Event.NEXT;
  }
}


var practice_loop;
function practice_loopLoopBegin(practice_loopLoopScheduler, snapshot) {
  return async function() {
    TrialHandler.fromSnapshot(snapshot); // update internal variables (.thisN etc) of the loop
    
    // set up handler to look after randomisation of conditions etc
    practice_loop = new TrialHandler({
      psychoJS: psychoJS,
      nReps: 1, method: TrialHandler.Method.RANDOM,
      extraInfo: expInfo, originPath: undefined,
      trialList: (((("data/sub-" + expInfo["participant"]) + "/") + expInfo["participant"]) + "_prac_audio.csv"),
      seed: undefined, name: 'practice_loop'
    });
    psychoJS.experiment.addLoop(practice_loop); // add the loop to the experiment
    currentLoop = practice_loop;  // we're now the current loop
    
    // Schedule all the trials in the trialList:
    for (const thisPractice_loop of practice_loop) {
      snapshot = practice_loop.getSnapshot();
      practice_loopLoopScheduler.add(importConditions(snapshot));
      practice_loopLoopScheduler.add(Instruction_PracticeRoutineBegin(snapshot));
      practice_loopLoopScheduler.add(Instruction_PracticeRoutineEachFrame());
      practice_loopLoopScheduler.add(Instruction_PracticeRoutineEnd(snapshot));
      practice_loopLoopScheduler.add(Practice_PlayRoutineBegin(snapshot));
      practice_loopLoopScheduler.add(Practice_PlayRoutineEachFrame());
      practice_loopLoopScheduler.add(Practice_PlayRoutineEnd(snapshot));
      practice_loopLoopScheduler.add(practice_loopLoopEndIteration(practice_loopLoopScheduler, snapshot));
    }
    
    return Scheduler.Event.NEXT;
  }
}


async function practice_loopLoopEnd() {
  // terminate loop
  psychoJS.experiment.removeLoop(practice_loop);
  // update the current loop from the ExperimentHandler
  if (psychoJS.experiment._unfinishedLoops.length>0)
    currentLoop = psychoJS.experiment._unfinishedLoops.at(-1);
  else
    currentLoop = psychoJS.experiment;  // so we use addData from the experiment
  return Scheduler.Event.NEXT;
}


function practice_loopLoopEndIteration(scheduler, snapshot) {
  // ------Prepare for next entry------
  return async function () {
    if (typeof snapshot !== 'undefined') {
      // ------Check if user ended loop early------
      if (snapshot.finished) {
        // Check for and save orphaned data
        if (psychoJS.experiment.isEntryEmpty()) {
          psychoJS.experiment.nextEntry(snapshot);
        }
        scheduler.stop();
      } else {
        psychoJS.experiment.nextEntry(snapshot);
      }
    return Scheduler.Event.NEXT;
    }
  };
}


var audio_read;
function audio_readLoopBegin(audio_readLoopScheduler, snapshot) {
  return async function() {
    TrialHandler.fromSnapshot(snapshot); // update internal variables (.thisN etc) of the loop
    
    // set up handler to look after randomisation of conditions etc
    audio_read = new TrialHandler({
      psychoJS: psychoJS,
      nReps: 1, method: TrialHandler.Method.SEQUENTIAL,
      extraInfo: expInfo, originPath: undefined,
      trialList: (((("data/sub-" + expInfo["participant"]) + "/") + expInfo["participant"]) + "_exp_audio.csv"),
      seed: undefined, name: 'audio_read'
    });
    psychoJS.experiment.addLoop(audio_read); // add the loop to the experiment
    currentLoop = audio_read;  // we're now the current loop
    
    // Schedule all the trials in the trialList:
    for (const thisAudio_read of audio_read) {
      snapshot = audio_read.getSnapshot();
      audio_readLoopScheduler.add(importConditions(snapshot));
      audio_readLoopScheduler.add(Inst_of_AudioRoutineBegin(snapshot));
      audio_readLoopScheduler.add(Inst_of_AudioRoutineEachFrame());
      audio_readLoopScheduler.add(Inst_of_AudioRoutineEnd(snapshot));
      audio_readLoopScheduler.add(Audio_PlayRoutineBegin(snapshot));
      audio_readLoopScheduler.add(Audio_PlayRoutineEachFrame());
      audio_readLoopScheduler.add(Audio_PlayRoutineEnd(snapshot));
      audio_readLoopScheduler.add(audio_readLoopEndIteration(audio_readLoopScheduler, snapshot));
    }
    
    return Scheduler.Event.NEXT;
  }
}


async function audio_readLoopEnd() {
  // terminate loop
  psychoJS.experiment.removeLoop(audio_read);
  // update the current loop from the ExperimentHandler
  if (psychoJS.experiment._unfinishedLoops.length>0)
    currentLoop = psychoJS.experiment._unfinishedLoops.at(-1);
  else
    currentLoop = psychoJS.experiment;  // so we use addData from the experiment
  return Scheduler.Event.NEXT;
}


function audio_readLoopEndIteration(scheduler, snapshot) {
  // ------Prepare for next entry------
  return async function () {
    if (typeof snapshot !== 'undefined') {
      // ------Check if user ended loop early------
      if (snapshot.finished) {
        // Check for and save orphaned data
        if (psychoJS.experiment.isEntryEmpty()) {
          psychoJS.experiment.nextEntry(snapshot);
        }
        scheduler.stop();
      } else {
        psychoJS.experiment.nextEntry(snapshot);
      }
    return Scheduler.Event.NEXT;
    }
  };
}


async function allLoopLoopEnd() {
  // terminate loop
  psychoJS.experiment.removeLoop(allLoop);
  // update the current loop from the ExperimentHandler
  if (psychoJS.experiment._unfinishedLoops.length>0)
    currentLoop = psychoJS.experiment._unfinishedLoops.at(-1);
  else
    currentLoop = psychoJS.experiment;  // so we use addData from the experiment
  return Scheduler.Event.NEXT;
}


function allLoopLoopEndIteration(scheduler, snapshot) {
  // ------Prepare for next entry------
  return async function () {
    if (typeof snapshot !== 'undefined') {
      // ------Check if user ended loop early------
      if (snapshot.finished) {
        // Check for and save orphaned data
        if (psychoJS.experiment.isEntryEmpty()) {
          psychoJS.experiment.nextEntry(snapshot);
        }
        scheduler.stop();
      } else {
        psychoJS.experiment.nextEntry(snapshot);
      }
    return Scheduler.Event.NEXT;
    }
  };
}


var t;
var frameN;
var continueRoutine;
var _Intro_key_allKeys;
var Intro_RoutineComponents;
function Intro_RoutineRoutineBegin(snapshot) {
  return async function () {
    TrialHandler.fromSnapshot(snapshot); // ensure that .thisN vals are up to date
    
    //--- Prepare to start Routine 'Intro_Routine' ---
    t = 0;
    Intro_RoutineClock.reset(); // clock
    frameN = -1;
    continueRoutine = true; // until we're told otherwise
    // update component parameters for each repeat
    Intro_key.keys = undefined;
    Intro_key.rt = undefined;
    _Intro_key_allKeys = [];
    // keep track of which components have finished
    Intro_RoutineComponents = [];
    Intro_RoutineComponents.push(Intro);
    Intro_RoutineComponents.push(Intro_key);
    
    for (const thisComponent of Intro_RoutineComponents)
      if ('status' in thisComponent)
        thisComponent.status = PsychoJS.Status.NOT_STARTED;
    return Scheduler.Event.NEXT;
  }
}


function Intro_RoutineRoutineEachFrame() {
  return async function () {
    //--- Loop for each frame of Routine 'Intro_Routine' ---
    // get current time
    t = Intro_RoutineClock.getTime();
    frameN = frameN + 1;// number of completed frames (so 0 is the first frame)
    // update/draw components on each frame
    
    // *Intro* updates
    if (t >= 0.0 && Intro.status === PsychoJS.Status.NOT_STARTED) {
      // keep track of start time/frame for later
      Intro.tStart = t;  // (not accounting for frame time here)
      Intro.frameNStart = frameN;  // exact frame index
      
      Intro.setAutoDraw(true);
    }

    
    // *Intro_key* updates
    if (t >= 1 && Intro_key.status === PsychoJS.Status.NOT_STARTED) {
      // keep track of start time/frame for later
      Intro_key.tStart = t;  // (not accounting for frame time here)
      Intro_key.frameNStart = frameN;  // exact frame index
      
      // keyboard checking is just starting
      psychoJS.window.callOnFlip(function() { Intro_key.clock.reset(); });  // t=0 on next screen flip
      psychoJS.window.callOnFlip(function() { Intro_key.start(); }); // start on screen flip
      psychoJS.window.callOnFlip(function() { Intro_key.clearEvents(); });
    }

    if (Intro_key.status === PsychoJS.Status.STARTED) {
      let theseKeys = Intro_key.getKeys({keyList: ['space'], waitRelease: false});
      _Intro_key_allKeys = _Intro_key_allKeys.concat(theseKeys);
      if (_Intro_key_allKeys.length > 0) {
        Intro_key.keys = _Intro_key_allKeys[_Intro_key_allKeys.length - 1].name;  // just the last key pressed
        Intro_key.rt = _Intro_key_allKeys[_Intro_key_allKeys.length - 1].rt;
        // a response ends the routine
        continueRoutine = false;
      }
    }
    
    // check for quit (typically the Esc key)
    if (psychoJS.experiment.experimentEnded || psychoJS.eventManager.getKeys({keyList:['escape']}).length > 0) {
      return quitPsychoJS('The [Escape] key was pressed. Goodbye!', false);
    }
    
    // check if the Routine should terminate
    if (!continueRoutine) {  // a component has requested a forced-end of Routine
      return Scheduler.Event.NEXT;
    }
    
    continueRoutine = false;  // reverts to True if at least one component still running
    for (const thisComponent of Intro_RoutineComponents)
      if ('status' in thisComponent && thisComponent.status !== PsychoJS.Status.FINISHED) {
        continueRoutine = true;
        break;
      }
    
    // refresh the screen if continuing
    if (continueRoutine) {
      return Scheduler.Event.FLIP_REPEAT;
    } else {
      return Scheduler.Event.NEXT;
    }
  };
}


function Intro_RoutineRoutineEnd(snapshot) {
  return async function () {
    //--- Ending Routine 'Intro_Routine' ---
    for (const thisComponent of Intro_RoutineComponents) {
      if (typeof thisComponent.setAutoDraw === 'function') {
        thisComponent.setAutoDraw(false);
      }
    }
    // update the trial handler
    if (currentLoop instanceof MultiStairHandler) {
      currentLoop.addResponse(Intro_key.corr, level);
    }
    psychoJS.experiment.addData('Intro_key.keys', Intro_key.keys);
    if (typeof Intro_key.keys !== 'undefined') {  // we had a response
        psychoJS.experiment.addData('Intro_key.rt', Intro_key.rt);
        routineTimer.reset();
        }
    
    Intro_key.stop();
    // the Routine "Intro_Routine" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset();
    
    // Routines running outside a loop should always advance the datafile row
    if (currentLoop === psychoJS.experiment) {
      psychoJS.experiment.nextEntry(snapshot);
    }
    return Scheduler.Event.NEXT;
  }
}


var _practice_key_allKeys;
var Instruction_PracticeComponents;
function Instruction_PracticeRoutineBegin(snapshot) {
  return async function () {
    TrialHandler.fromSnapshot(snapshot); // ensure that .thisN vals are up to date
    
    //--- Prepare to start Routine 'Instruction_Practice' ---
    t = 0;
    Instruction_PracticeClock.reset(); // clock
    frameN = -1;
    continueRoutine = true; // until we're told otherwise
    // update component parameters for each repeat
    practice_key.keys = undefined;
    practice_key.rt = undefined;
    _practice_key_allKeys = [];
    // keep track of which components have finished
    Instruction_PracticeComponents = [];
    Instruction_PracticeComponents.push(practice_intro_text);
    Instruction_PracticeComponents.push(practice_key);
    
    for (const thisComponent of Instruction_PracticeComponents)
      if ('status' in thisComponent)
        thisComponent.status = PsychoJS.Status.NOT_STARTED;
    return Scheduler.Event.NEXT;
  }
}


function Instruction_PracticeRoutineEachFrame() {
  return async function () {
    //--- Loop for each frame of Routine 'Instruction_Practice' ---
    // get current time
    t = Instruction_PracticeClock.getTime();
    frameN = frameN + 1;// number of completed frames (so 0 is the first frame)
    // update/draw components on each frame
    
    // *practice_intro_text* updates
    if (t >= 0.0 && practice_intro_text.status === PsychoJS.Status.NOT_STARTED) {
      // keep track of start time/frame for later
      practice_intro_text.tStart = t;  // (not accounting for frame time here)
      practice_intro_text.frameNStart = frameN;  // exact frame index
      
      practice_intro_text.setAutoDraw(true);
    }

    
    // *practice_key* updates
    if (t >= 0.0 && practice_key.status === PsychoJS.Status.NOT_STARTED) {
      // keep track of start time/frame for later
      practice_key.tStart = t;  // (not accounting for frame time here)
      practice_key.frameNStart = frameN;  // exact frame index
      
      // keyboard checking is just starting
      psychoJS.window.callOnFlip(function() { practice_key.clock.reset(); });  // t=0 on next screen flip
      psychoJS.window.callOnFlip(function() { practice_key.start(); }); // start on screen flip
      psychoJS.window.callOnFlip(function() { practice_key.clearEvents(); });
    }

    if (practice_key.status === PsychoJS.Status.STARTED) {
      let theseKeys = practice_key.getKeys({keyList: ['space'], waitRelease: false});
      _practice_key_allKeys = _practice_key_allKeys.concat(theseKeys);
      if (_practice_key_allKeys.length > 0) {
        practice_key.keys = _practice_key_allKeys[_practice_key_allKeys.length - 1].name;  // just the last key pressed
        practice_key.rt = _practice_key_allKeys[_practice_key_allKeys.length - 1].rt;
        // a response ends the routine
        continueRoutine = false;
      }
    }
    
    // check for quit (typically the Esc key)
    if (psychoJS.experiment.experimentEnded || psychoJS.eventManager.getKeys({keyList:['escape']}).length > 0) {
      return quitPsychoJS('The [Escape] key was pressed. Goodbye!', false);
    }
    
    // check if the Routine should terminate
    if (!continueRoutine) {  // a component has requested a forced-end of Routine
      return Scheduler.Event.NEXT;
    }
    
    continueRoutine = false;  // reverts to True if at least one component still running
    for (const thisComponent of Instruction_PracticeComponents)
      if ('status' in thisComponent && thisComponent.status !== PsychoJS.Status.FINISHED) {
        continueRoutine = true;
        break;
      }
    
    // refresh the screen if continuing
    if (continueRoutine) {
      return Scheduler.Event.FLIP_REPEAT;
    } else {
      return Scheduler.Event.NEXT;
    }
  };
}


function Instruction_PracticeRoutineEnd(snapshot) {
  return async function () {
    //--- Ending Routine 'Instruction_Practice' ---
    for (const thisComponent of Instruction_PracticeComponents) {
      if (typeof thisComponent.setAutoDraw === 'function') {
        thisComponent.setAutoDraw(false);
      }
    }
    // update the trial handler
    if (currentLoop instanceof MultiStairHandler) {
      currentLoop.addResponse(practice_key.corr, level);
    }
    psychoJS.experiment.addData('practice_key.keys', practice_key.keys);
    if (typeof practice_key.keys !== 'undefined') {  // we had a response
        psychoJS.experiment.addData('practice_key.rt', practice_key.rt);
        routineTimer.reset();
        }
    
    practice_key.stop();
    // the Routine "Instruction_Practice" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset();
    
    // Routines running outside a loop should always advance the datafile row
    if (currentLoop === psychoJS.experiment) {
      psychoJS.experiment.nextEntry(snapshot);
    }
    return Scheduler.Event.NEXT;
  }
}


var counter;
var space_press;
var timer;
var all_timer;
var result;
var shape;
var count;
var _practice_Segment_key_allKeys;
var Practice_PlayComponents;
function Practice_PlayRoutineBegin(snapshot) {
  return async function () {
    TrialHandler.fromSnapshot(snapshot); // ensure that .thisN vals are up to date
    
    //--- Prepare to start Routine 'Practice_Play' ---
    t = 0;
    Practice_PlayClock.reset(); // clock
    frameN = -1;
    continueRoutine = true; // until we're told otherwise
    // update component parameters for each repeat
    // Run 'Begin Routine' code from practice_code_control
    counter = 0;
    space_press = false;
    timer = new util.Clock();
    timer.reset();
    all_timer = new util.Clock();
    all_timer.reset();
    result = [];
    shape = "resources/empty.png";
    count = new util.CountdownTimer(0);
    psychoJS.eventManager.clearEvents({"eventType": "keyboard"});
    practice_Stories = new sound.Sound({
    win: psychoJS.window,
    value: Story_Path,
    secs: -1,
    });
    practice_Stories.setVolume(1.0);
    practice_Segment_key.keys = undefined;
    practice_Segment_key.rt = undefined;
    _practice_Segment_key_allKeys = [];
    // keep track of which components have finished
    Practice_PlayComponents = [];
    Practice_PlayComponents.push(practice_Stories);
    Practice_PlayComponents.push(practice_Segment_key);
    Practice_PlayComponents.push(practice_text);
    Practice_PlayComponents.push(practice_note);
    Practice_PlayComponents.push(button);
    
    for (const thisComponent of Practice_PlayComponents)
      if ('status' in thisComponent)
        thisComponent.status = PsychoJS.Status.NOT_STARTED;
    return Scheduler.Event.NEXT;
  }
}


var current_time;
var keys;
function Practice_PlayRoutineEachFrame() {
  return async function () {
    //--- Loop for each frame of Routine 'Practice_Play' ---
    // get current time
    t = Practice_PlayClock.getTime();
    frameN = frameN + 1;// number of completed frames (so 0 is the first frame)
    // update/draw components on each frame
    // Run 'Each Frame' code from practice_code_control
    current_time = timer.getTime();
    keys = psychoJS.eventManager.getKeys("space").length;
    if ((count.getTime() > 0)) {
        shape = "+";
    } else {
        shape = "";
        if (keys) {
            count = new util.CountdownTimer(1);
            psychoJS.experiment.addData("story_num", 0);
            result.push(all_timer.getTime());
            psychoJS.experiment.addData("timestamp", result);
        }
    }
    if ((practice_Stories.status === PsychoJS.Status.FINISHED)) {
        continueRoutine = false;
    }
    
    // start/stop practice_Stories
    if (t >= 0.0 && practice_Stories.status === PsychoJS.Status.NOT_STARTED) {
      // keep track of start time/frame for later
      practice_Stories.tStart = t;  // (not accounting for frame time here)
      practice_Stories.frameNStart = frameN;  // exact frame index
      
      psychoJS.window.callOnFlip(function(){ practice_Stories.play(); });  // screen flip
      practice_Stories.status = PsychoJS.Status.STARTED;
    }
    if (t >= (practice_Stories.getDuration() + practice_Stories.tStart)     && practice_Stories.status === PsychoJS.Status.STARTED) {
      practice_Stories.stop();  // stop the sound (if longer than duration)
      practice_Stories.status = PsychoJS.Status.FINISHED;
    }
    
    // *practice_Segment_key* updates
    if (t >= 1 && practice_Segment_key.status === PsychoJS.Status.NOT_STARTED) {
      // keep track of start time/frame for later
      practice_Segment_key.tStart = t;  // (not accounting for frame time here)
      practice_Segment_key.frameNStart = frameN;  // exact frame index
      
      // keyboard checking is just starting
      psychoJS.window.callOnFlip(function() { practice_Segment_key.clock.reset(); });  // t=0 on next screen flip
      psychoJS.window.callOnFlip(function() { practice_Segment_key.start(); }); // start on screen flip
      psychoJS.window.callOnFlip(function() { practice_Segment_key.clearEvents(); });
    }

    if (practice_Segment_key.status === PsychoJS.Status.STARTED) {
      let theseKeys = practice_Segment_key.getKeys({keyList: ['space', 'escape'], waitRelease: false});
      _practice_Segment_key_allKeys = _practice_Segment_key_allKeys.concat(theseKeys);
      if (_practice_Segment_key_allKeys.length > 0) {
        practice_Segment_key.keys = _practice_Segment_key_allKeys[_practice_Segment_key_allKeys.length - 1].name;  // just the last key pressed
        practice_Segment_key.rt = _practice_Segment_key_allKeys[_practice_Segment_key_allKeys.length - 1].rt;
      }
    }
    
    
    // *practice_text* updates
    if (t >= 0.0 && practice_text.status === PsychoJS.Status.NOT_STARTED) {
      // keep track of start time/frame for later
      practice_text.tStart = t;  // (not accounting for frame time here)
      practice_text.frameNStart = frameN;  // exact frame index
      
      practice_text.setAutoDraw(true);
    }

    
    if (practice_text.status === PsychoJS.Status.STARTED){ // only update if being drawn
      practice_text.setText(shape, false);
    }
    
    // *practice_note* updates
    if (t >= 0.0 && practice_note.status === PsychoJS.Status.NOT_STARTED) {
      // keep track of start time/frame for later
      practice_note.tStart = t;  // (not accounting for frame time here)
      practice_note.frameNStart = frameN;  // exact frame index
      
      practice_note.setAutoDraw(true);
    }

    
    // *button* updates
    if (t >= 0 && button.status === PsychoJS.Status.NOT_STARTED) {
      // keep track of start time/frame for later
      button.tStart = t;  // (not accounting for frame time here)
      button.frameNStart = frameN;  // exact frame index
      
      button.setAutoDraw(true);
    }

    if (button.status === PsychoJS.Status.STARTED) {
      // check whether button has been pressed
      if (button.isClicked) {
        if (!button.wasClicked) {
          // store time of first click
          button.timesOn.push(button.clock.getTime());
          button.numClicks += 1;
          // store time clicked until
          button.timesOff.push(button.clock.getTime());
        } else {
          // update time clicked until;
          button.timesOff[button.timesOff.length - 1] = button.clock.getTime();
        }
        if (!button.wasClicked) {
          // end routine when button is clicked
          continueRoutine = false;
        }
        // if button is still clicked next frame, it is not a new click
        button.wasClicked = true;
      } else {
        // if button is clicked next frame, it is a new click
        button.wasClicked = false;
      }
    } else {
      // keep clock at 0 if button hasn't started / has finished
      button.clock.reset();
      // if button is clicked next frame, it is a new click
      button.wasClicked = false;
    }
    // check for quit (typically the Esc key)
    if (psychoJS.experiment.experimentEnded || psychoJS.eventManager.getKeys({keyList:['escape']}).length > 0) {
      return quitPsychoJS('The [Escape] key was pressed. Goodbye!', false);
    }
    
    // check if the Routine should terminate
    if (!continueRoutine) {  // a component has requested a forced-end of Routine
      return Scheduler.Event.NEXT;
    }
    
    continueRoutine = false;  // reverts to True if at least one component still running
    for (const thisComponent of Practice_PlayComponents)
      if ('status' in thisComponent && thisComponent.status !== PsychoJS.Status.FINISHED) {
        continueRoutine = true;
        break;
      }
    
    // refresh the screen if continuing
    if (continueRoutine) {
      return Scheduler.Event.FLIP_REPEAT;
    } else {
      return Scheduler.Event.NEXT;
    }
  };
}


function Practice_PlayRoutineEnd(snapshot) {
  return async function () {
    //--- Ending Routine 'Practice_Play' ---
    for (const thisComponent of Practice_PlayComponents) {
      if (typeof thisComponent.setAutoDraw === 'function') {
        thisComponent.setAutoDraw(false);
      }
    }
    // Run 'End Routine' code from practice_code_control
    tr += 1;
    
    practice_Stories.stop();  // ensure sound has stopped at end of routine
    // update the trial handler
    if (currentLoop instanceof MultiStairHandler) {
      currentLoop.addResponse(practice_Segment_key.corr, level);
    }
    psychoJS.experiment.addData('practice_Segment_key.keys', practice_Segment_key.keys);
    if (typeof practice_Segment_key.keys !== 'undefined') {  // we had a response
        psychoJS.experiment.addData('practice_Segment_key.rt', practice_Segment_key.rt);
        }
    
    practice_Segment_key.stop();
    psychoJS.experiment.addData('button.numClicks', button.numClicks);
    psychoJS.experiment.addData('button.timesOn', button.timesOn);
    psychoJS.experiment.addData('button.timesOff', button.timesOff);
    // the Routine "Practice_Play" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset();
    
    // Routines running outside a loop should always advance the datafile row
    if (currentLoop === psychoJS.experiment) {
      psychoJS.experiment.nextEntry(snapshot);
    }
    return Scheduler.Event.NEXT;
  }
}


var _key_resp_inst_allKeys;
var Inst_of_AudioComponents;
function Inst_of_AudioRoutineBegin(snapshot) {
  return async function () {
    TrialHandler.fromSnapshot(snapshot); // ensure that .thisN vals are up to date
    
    //--- Prepare to start Routine 'Inst_of_Audio' ---
    t = 0;
    Inst_of_AudioClock.reset(); // clock
    frameN = -1;
    continueRoutine = true; // until we're told otherwise
    // update component parameters for each repeat
    key_resp_inst.keys = undefined;
    key_resp_inst.rt = undefined;
    _key_resp_inst_allKeys = [];
    // keep track of which components have finished
    Inst_of_AudioComponents = [];
    Inst_of_AudioComponents.push(instruction);
    Inst_of_AudioComponents.push(key_resp_inst);
    
    for (const thisComponent of Inst_of_AudioComponents)
      if ('status' in thisComponent)
        thisComponent.status = PsychoJS.Status.NOT_STARTED;
    return Scheduler.Event.NEXT;
  }
}


function Inst_of_AudioRoutineEachFrame() {
  return async function () {
    //--- Loop for each frame of Routine 'Inst_of_Audio' ---
    // get current time
    t = Inst_of_AudioClock.getTime();
    frameN = frameN + 1;// number of completed frames (so 0 is the first frame)
    // update/draw components on each frame
    
    // *instruction* updates
    if (t >= 0.0 && instruction.status === PsychoJS.Status.NOT_STARTED) {
      // keep track of start time/frame for later
      instruction.tStart = t;  // (not accounting for frame time here)
      instruction.frameNStart = frameN;  // exact frame index
      
      instruction.setAutoDraw(true);
    }

    
    // *key_resp_inst* updates
    if (t >= 1 && key_resp_inst.status === PsychoJS.Status.NOT_STARTED) {
      // keep track of start time/frame for later
      key_resp_inst.tStart = t;  // (not accounting for frame time here)
      key_resp_inst.frameNStart = frameN;  // exact frame index
      
      // keyboard checking is just starting
      psychoJS.window.callOnFlip(function() { key_resp_inst.clock.reset(); });  // t=0 on next screen flip
      psychoJS.window.callOnFlip(function() { key_resp_inst.start(); }); // start on screen flip
      psychoJS.window.callOnFlip(function() { key_resp_inst.clearEvents(); });
    }

    if (key_resp_inst.status === PsychoJS.Status.STARTED) {
      let theseKeys = key_resp_inst.getKeys({keyList: ['space', 'escape'], waitRelease: false});
      _key_resp_inst_allKeys = _key_resp_inst_allKeys.concat(theseKeys);
      if (_key_resp_inst_allKeys.length > 0) {
        key_resp_inst.keys = _key_resp_inst_allKeys[_key_resp_inst_allKeys.length - 1].name;  // just the last key pressed
        key_resp_inst.rt = _key_resp_inst_allKeys[_key_resp_inst_allKeys.length - 1].rt;
        // a response ends the routine
        continueRoutine = false;
      }
    }
    
    // Run 'Each Frame' code from saveData_code
    if (psychoJS.eventManager.getKeys("escape")) {
        exp.saveAsWideText(`data/sub-${expInfo["participant"]}/${expInfo["participant"]}_segmentation_data.csv`);
        core.quit();
    }
    
    // check for quit (typically the Esc key)
    if (psychoJS.experiment.experimentEnded || psychoJS.eventManager.getKeys({keyList:['escape']}).length > 0) {
      return quitPsychoJS('The [Escape] key was pressed. Goodbye!', false);
    }
    
    // check if the Routine should terminate
    if (!continueRoutine) {  // a component has requested a forced-end of Routine
      return Scheduler.Event.NEXT;
    }
    
    continueRoutine = false;  // reverts to True if at least one component still running
    for (const thisComponent of Inst_of_AudioComponents)
      if ('status' in thisComponent && thisComponent.status !== PsychoJS.Status.FINISHED) {
        continueRoutine = true;
        break;
      }
    
    // refresh the screen if continuing
    if (continueRoutine) {
      return Scheduler.Event.FLIP_REPEAT;
    } else {
      return Scheduler.Event.NEXT;
    }
  };
}


function Inst_of_AudioRoutineEnd(snapshot) {
  return async function () {
    //--- Ending Routine 'Inst_of_Audio' ---
    for (const thisComponent of Inst_of_AudioComponents) {
      if (typeof thisComponent.setAutoDraw === 'function') {
        thisComponent.setAutoDraw(false);
      }
    }
    // update the trial handler
    if (currentLoop instanceof MultiStairHandler) {
      currentLoop.addResponse(key_resp_inst.corr, level);
    }
    psychoJS.experiment.addData('key_resp_inst.keys', key_resp_inst.keys);
    if (typeof key_resp_inst.keys !== 'undefined') {  // we had a response
        psychoJS.experiment.addData('key_resp_inst.rt', key_resp_inst.rt);
        routineTimer.reset();
        }
    
    key_resp_inst.stop();
    // the Routine "Inst_of_Audio" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset();
    
    // Routines running outside a loop should always advance the datafile row
    if (currentLoop === psychoJS.experiment) {
      psychoJS.experiment.nextEntry(snapshot);
    }
    return Scheduler.Event.NEXT;
  }
}


var _Segment_key_allKeys;
var Audio_PlayComponents;
function Audio_PlayRoutineBegin(snapshot) {
  return async function () {
    TrialHandler.fromSnapshot(snapshot); // ensure that .thisN vals are up to date
    
    //--- Prepare to start Routine 'Audio_Play' ---
    t = 0;
    Audio_PlayClock.reset(); // clock
    frameN = -1;
    continueRoutine = true; // until we're told otherwise
    // update component parameters for each repeat
    Stories = new sound.Sound({
    win: psychoJS.window,
    value: Story_Path,
    secs: -1,
    });
    Stories.setVolume(1.0);
    // Run 'Begin Routine' code from code_control
    counter = 0;
    space_press = false;
    timer = new util.Clock();
    timer.reset();
    all_timer = new util.Clock();
    all_timer.reset();
    result = [];
    shape = "resources/empty.png";
    count = new util.CountdownTimer(0);
    psychoJS.eventManager.clearEvents({"eventType": "keyboard"});
    Segment_key.keys = undefined;
    Segment_key.rt = undefined;
    _Segment_key_allKeys = [];
    // keep track of which components have finished
    Audio_PlayComponents = [];
    Audio_PlayComponents.push(Stories);
    Audio_PlayComponents.push(Segment_key);
    Audio_PlayComponents.push(text);
    Audio_PlayComponents.push(note);
    Audio_PlayComponents.push(button_2);
    
    for (const thisComponent of Audio_PlayComponents)
      if ('status' in thisComponent)
        thisComponent.status = PsychoJS.Status.NOT_STARTED;
    return Scheduler.Event.NEXT;
  }
}


function Audio_PlayRoutineEachFrame() {
  return async function () {
    //--- Loop for each frame of Routine 'Audio_Play' ---
    // get current time
    t = Audio_PlayClock.getTime();
    frameN = frameN + 1;// number of completed frames (so 0 is the first frame)
    // update/draw components on each frame
    // start/stop Stories
    if (t >= 0.0 && Stories.status === PsychoJS.Status.NOT_STARTED) {
      // keep track of start time/frame for later
      Stories.tStart = t;  // (not accounting for frame time here)
      Stories.frameNStart = frameN;  // exact frame index
      
      psychoJS.window.callOnFlip(function(){ Stories.play(); });  // screen flip
      Stories.status = PsychoJS.Status.STARTED;
    }
    if (t >= (Stories.getDuration() + Stories.tStart)     && Stories.status === PsychoJS.Status.STARTED) {
      Stories.stop();  // stop the sound (if longer than duration)
      Stories.status = PsychoJS.Status.FINISHED;
    }
    // Run 'Each Frame' code from code_control
    current_time = timer.getTime();
    keys = psychoJS.eventManager.getKeys("space").length;
    if ((count.getTime() > 0)) {
        shape = "+";
    } else {
        shape = "";
        if (keys) {
            count = new util.CountdownTimer(1);
            psychoJS.experiment.addData("story_num", 1);
            result.push(all_timer.getTime());
            psychoJS.experiment.addData("timestamp", result);
        }
    }
    if ((Stories.status === PsychoJS.Status.FINISHED)) {
        continueRoutine = false;
    }
    
    
    // *Segment_key* updates
    if (t >= 1.0 && Segment_key.status === PsychoJS.Status.NOT_STARTED) {
      // keep track of start time/frame for later
      Segment_key.tStart = t;  // (not accounting for frame time here)
      Segment_key.frameNStart = frameN;  // exact frame index
      
      // keyboard checking is just starting
      psychoJS.window.callOnFlip(function() { Segment_key.clock.reset(); });  // t=0 on next screen flip
      psychoJS.window.callOnFlip(function() { Segment_key.start(); }); // start on screen flip
      psychoJS.window.callOnFlip(function() { Segment_key.clearEvents(); });
    }

    if (Segment_key.status === PsychoJS.Status.STARTED) {
      let theseKeys = Segment_key.getKeys({keyList: ['space', 'escape'], waitRelease: false});
      _Segment_key_allKeys = _Segment_key_allKeys.concat(theseKeys);
      if (_Segment_key_allKeys.length > 0) {
        Segment_key.keys = _Segment_key_allKeys[_Segment_key_allKeys.length - 1].name;  // just the last key pressed
        Segment_key.rt = _Segment_key_allKeys[_Segment_key_allKeys.length - 1].rt;
      }
    }
    
    
    // *text* updates
    if (t >= 0 && text.status === PsychoJS.Status.NOT_STARTED) {
      // keep track of start time/frame for later
      text.tStart = t;  // (not accounting for frame time here)
      text.frameNStart = frameN;  // exact frame index
      
      text.setAutoDraw(true);
    }

    
    if (text.status === PsychoJS.Status.STARTED){ // only update if being drawn
      text.setText(shape, false);
    }
    
    // *note* updates
    if (t >= 0.0 && note.status === PsychoJS.Status.NOT_STARTED) {
      // keep track of start time/frame for later
      note.tStart = t;  // (not accounting for frame time here)
      note.frameNStart = frameN;  // exact frame index
      
      note.setAutoDraw(true);
    }

    
    // *button_2* updates
    if (t >= 0 && button_2.status === PsychoJS.Status.NOT_STARTED) {
      // keep track of start time/frame for later
      button_2.tStart = t;  // (not accounting for frame time here)
      button_2.frameNStart = frameN;  // exact frame index
      
      button_2.setAutoDraw(true);
    }

    if (button_2.status === PsychoJS.Status.STARTED) {
      // check whether button_2 has been pressed
      if (button_2.isClicked) {
        if (!button_2.wasClicked) {
          // store time of first click
          button_2.timesOn.push(button_2.clock.getTime());
          button_2.numClicks += 1;
          // store time clicked until
          button_2.timesOff.push(button_2.clock.getTime());
        } else {
          // update time clicked until;
          button_2.timesOff[button_2.timesOff.length - 1] = button_2.clock.getTime();
        }
        if (!button_2.wasClicked) {
          // end routine when button_2 is clicked
          continueRoutine = false;
        }
        // if button_2 is still clicked next frame, it is not a new click
        button_2.wasClicked = true;
      } else {
        // if button_2 is clicked next frame, it is a new click
        button_2.wasClicked = false;
      }
    } else {
      // keep clock at 0 if button_2 hasn't started / has finished
      button_2.clock.reset();
      // if button_2 is clicked next frame, it is a new click
      button_2.wasClicked = false;
    }
    // check for quit (typically the Esc key)
    if (psychoJS.experiment.experimentEnded || psychoJS.eventManager.getKeys({keyList:['escape']}).length > 0) {
      return quitPsychoJS('The [Escape] key was pressed. Goodbye!', false);
    }
    
    // check if the Routine should terminate
    if (!continueRoutine) {  // a component has requested a forced-end of Routine
      return Scheduler.Event.NEXT;
    }
    
    continueRoutine = false;  // reverts to True if at least one component still running
    for (const thisComponent of Audio_PlayComponents)
      if ('status' in thisComponent && thisComponent.status !== PsychoJS.Status.FINISHED) {
        continueRoutine = true;
        break;
      }
    
    // refresh the screen if continuing
    if (continueRoutine) {
      return Scheduler.Event.FLIP_REPEAT;
    } else {
      return Scheduler.Event.NEXT;
    }
  };
}


function Audio_PlayRoutineEnd(snapshot) {
  return async function () {
    //--- Ending Routine 'Audio_Play' ---
    for (const thisComponent of Audio_PlayComponents) {
      if (typeof thisComponent.setAutoDraw === 'function') {
        thisComponent.setAutoDraw(false);
      }
    }
    Stories.stop();  // ensure sound has stopped at end of routine
    // Run 'End Routine' code from code_control
    tr += 1;
    
    // update the trial handler
    if (currentLoop instanceof MultiStairHandler) {
      currentLoop.addResponse(Segment_key.corr, level);
    }
    psychoJS.experiment.addData('Segment_key.keys', Segment_key.keys);
    if (typeof Segment_key.keys !== 'undefined') {  // we had a response
        psychoJS.experiment.addData('Segment_key.rt', Segment_key.rt);
        }
    
    Segment_key.stop();
    psychoJS.experiment.addData('button_2.numClicks', button_2.numClicks);
    psychoJS.experiment.addData('button_2.timesOn', button_2.timesOn);
    psychoJS.experiment.addData('button_2.timesOff', button_2.timesOff);
    // the Routine "Audio_Play" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset();
    
    // Routines running outside a loop should always advance the datafile row
    if (currentLoop === psychoJS.experiment) {
      psychoJS.experiment.nextEntry(snapshot);
    }
    return Scheduler.Event.NEXT;
  }
}


var _end_key_allKeys;
var EndComponents;
function EndRoutineBegin(snapshot) {
  return async function () {
    TrialHandler.fromSnapshot(snapshot); // ensure that .thisN vals are up to date
    
    //--- Prepare to start Routine 'End' ---
    t = 0;
    EndClock.reset(); // clock
    frameN = -1;
    continueRoutine = true; // until we're told otherwise
    // update component parameters for each repeat
    end_key.keys = undefined;
    end_key.rt = undefined;
    _end_key_allKeys = [];
    // keep track of which components have finished
    EndComponents = [];
    EndComponents.push(TY);
    EndComponents.push(end_key);
    
    for (const thisComponent of EndComponents)
      if ('status' in thisComponent)
        thisComponent.status = PsychoJS.Status.NOT_STARTED;
    return Scheduler.Event.NEXT;
  }
}


function EndRoutineEachFrame() {
  return async function () {
    //--- Loop for each frame of Routine 'End' ---
    // get current time
    t = EndClock.getTime();
    frameN = frameN + 1;// number of completed frames (so 0 is the first frame)
    // update/draw components on each frame
    
    // *TY* updates
    if (t >= 0.0 && TY.status === PsychoJS.Status.NOT_STARTED) {
      // keep track of start time/frame for later
      TY.tStart = t;  // (not accounting for frame time here)
      TY.frameNStart = frameN;  // exact frame index
      
      TY.setAutoDraw(true);
    }

    
    // *end_key* updates
    if (t >= 0.0 && end_key.status === PsychoJS.Status.NOT_STARTED) {
      // keep track of start time/frame for later
      end_key.tStart = t;  // (not accounting for frame time here)
      end_key.frameNStart = frameN;  // exact frame index
      
      // keyboard checking is just starting
      psychoJS.window.callOnFlip(function() { end_key.clock.reset(); });  // t=0 on next screen flip
      psychoJS.window.callOnFlip(function() { end_key.start(); }); // start on screen flip
      psychoJS.window.callOnFlip(function() { end_key.clearEvents(); });
    }

    if (end_key.status === PsychoJS.Status.STARTED) {
      let theseKeys = end_key.getKeys({keyList: ['space'], waitRelease: false});
      _end_key_allKeys = _end_key_allKeys.concat(theseKeys);
      if (_end_key_allKeys.length > 0) {
        end_key.keys = _end_key_allKeys[_end_key_allKeys.length - 1].name;  // just the last key pressed
        end_key.rt = _end_key_allKeys[_end_key_allKeys.length - 1].rt;
        // a response ends the routine
        continueRoutine = false;
      }
    }
    
    // check for quit (typically the Esc key)
    if (psychoJS.experiment.experimentEnded || psychoJS.eventManager.getKeys({keyList:['escape']}).length > 0) {
      return quitPsychoJS('The [Escape] key was pressed. Goodbye!', false);
    }
    
    // check if the Routine should terminate
    if (!continueRoutine) {  // a component has requested a forced-end of Routine
      return Scheduler.Event.NEXT;
    }
    
    continueRoutine = false;  // reverts to True if at least one component still running
    for (const thisComponent of EndComponents)
      if ('status' in thisComponent && thisComponent.status !== PsychoJS.Status.FINISHED) {
        continueRoutine = true;
        break;
      }
    
    // refresh the screen if continuing
    if (continueRoutine) {
      return Scheduler.Event.FLIP_REPEAT;
    } else {
      return Scheduler.Event.NEXT;
    }
  };
}


function EndRoutineEnd(snapshot) {
  return async function () {
    //--- Ending Routine 'End' ---
    for (const thisComponent of EndComponents) {
      if (typeof thisComponent.setAutoDraw === 'function') {
        thisComponent.setAutoDraw(false);
      }
    }
    // update the trial handler
    if (currentLoop instanceof MultiStairHandler) {
      currentLoop.addResponse(end_key.corr, level);
    }
    psychoJS.experiment.addData('end_key.keys', end_key.keys);
    if (typeof end_key.keys !== 'undefined') {  // we had a response
        psychoJS.experiment.addData('end_key.rt', end_key.rt);
        routineTimer.reset();
        }
    
    end_key.stop();
    // the Routine "End" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset();
    
    // Routines running outside a loop should always advance the datafile row
    if (currentLoop === psychoJS.experiment) {
      psychoJS.experiment.nextEntry(snapshot);
    }
    return Scheduler.Event.NEXT;
  }
}


function importConditions(currentLoop) {
  return async function () {
    psychoJS.importAttributes(currentLoop.getCurrentTrial());
    return Scheduler.Event.NEXT;
    };
}


async function quitPsychoJS(message, isCompleted) {
  // Check for and save orphaned data
  if (psychoJS.experiment.isEntryEmpty()) {
    psychoJS.experiment.nextEntry();
  }
  
  
  
  
  
  
  psychoJS.window.close();
  psychoJS.quit({message: message, isCompleted: isCompleted});
  
  return Scheduler.Event.QUIT;
}
