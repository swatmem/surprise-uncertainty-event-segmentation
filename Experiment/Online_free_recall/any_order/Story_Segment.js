/********************** 
 * Story_Segment *
 **********************/

import { core, data, sound, util, visual, hardware } from './lib/psychojs-2023.2.3.js';
const { PsychoJS } = core;
const { TrialHandler, MultiStairHandler } = data;
const { Scheduler } = util;
//some handy aliases as in the psychopy scripts;
const { abs, sin, cos, PI: pi, sqrt } = Math;
const { round } = util;


// store info about the experiment session:
let expName = 'Story_Segment';  // from the Builder filename that created this script
let expInfo = {
    'participant': `${util.pad(Number.parseFloat(util.randint(0, 999999)).toFixed(0), 6)}`,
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
  waitBlanking: true,
  backgroundImage: '',
  backgroundFit: 'none',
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
const trialsLoopScheduler = new Scheduler(psychoJS);
flowScheduler.add(trialsLoopBegin(trialsLoopScheduler));
flowScheduler.add(trialsLoopScheduler);
flowScheduler.add(trialsLoopEnd);












flowScheduler.add(quitPsychoJS, '', true);

// quit if user presses Cancel in dialog box:
dialogCancelScheduler.add(quitPsychoJS, '', false);

var rdn, storyPath;
rdn = Math.random();
if (rdn > .5) {
    storyPath = 'resources/Scenario_49_male.mp3';
} else {
    storyPath = 'resources/Scenario_49_female.mp3';
}
console.log('Story',rdn, storyPath);

var practicePath;
rdn = Math.random();
if (rdn < .3333) {
    practicePath = 'resources/A_Story_about_a_Farmer_and_His_Prisoner_Son.mp3';
} else if (rdn >= .3333 && rdn < .6666) {
    practicePath = 'resources/Spiritual_Thunderstorm.mp3';
} else {
    practicePath = 'resources/The_Huntress.mp3';
}
console.log('Practice',rdn, practicePath);

var mturk_exp;
psychoJS.start({
  expName: expName,
  expInfo: expInfo,
  resources: [
    // libraries:
    {'surveyLibrary': true},
    // resources:
    {'surveyId': '49b36877-5757-4988-a207-f4d531e92b4f'},
    {'surveyId': 'a2ce853a-5bda-4b2d-b126-a51c3e4aa186'},
    {'surveyId': 'b3e5f6f5-a8a8-4a8a-92ec-7c9eba445ac4'},
    {'name': practicePath, 'path': practicePath},
    {'name': storyPath, 'path': storyPath},
  ]
});

psychoJS.experimentLogger.setLevel(core.Logger.ServerLevel.EXP);


var currentLoop;
var frameDur;
async function updateInfo() {
  currentLoop = psychoJS.experiment;  // right now there are no loops
  expInfo['date'] = util.MonotonicClock.getDateStr();  // add a simple timestamp
  expInfo['expName'] = expName;
  expInfo['psychopyVersion'] = '2023.2.3';
  expInfo['OS'] = window.navigator.platform;


  // store frame rate of monitor if we can measure it successfully
  expInfo['frameRate'] = psychoJS.window.getActualFrameRate();
  if (typeof expInfo['frameRate'] !== 'undefined')
    frameDur = 1.0 / Math.round(expInfo['frameRate']);
  else
    frameDur = 1.0 / 60.0; // couldn't get a reliable measure so guess

  // add info from the URL:
  util.addInfoFromUrl(expInfo);
  

  
  psychoJS.experiment.dataFileName = (("." + "/") + `data/${expInfo["participant"]}_${expName}_${expInfo["date"]}`);
  psychoJS.experiment.field_separator = '\t';


  return Scheduler.Event.NEXT;
}


var Intro_RoutineClock;
var Intro;
var Intro_key;
var Instruction_PracticeClock;
var text;
var practice_key;
var Practice_PlayClock;
var tr;
var practice_Stories;
var practice_text;
var practice_note;
var button;
var Practice_free_recallClock;
var practice_fr;
var practcie_fr_end;
var free_recall_tip;
var End_button;
var Inst_of_AudioClock;
var instruction;
var key_resp_inst;
var Audio_PlayClock;
var plus_sign;
var notes;
var button_2;
var Stories;
var free_recallClock;
var fr_textbox;
var fr_end;
var free_recall_tip_2;
var End_button_2;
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
    text: 'Welcome! \n\nIn this experiment, you will be asked to listen to a story and recall the story afterwards. During recall, please type what you have remembered in any order.\n\nPlease type in complete sentences and use a blank line to separate two paragraphs.\n\nYou will begin with a brief practice story of about 2 minutes, followed by the main story of about 12 minutes. Press SPACE to proceed. ',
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
  text = new visual.TextStim({
    win: psychoJS.window,
    name: 'text',
    text: "First, you will listen to a practice story for about 2 minutes. Please listen attentively to the story and memorize as much of the story as you can. After it ends, you will be automatically directed to the next page and can begin typing. When you are finished, you can press the button at the bottom of the screen to end the task.\n\nYou should be typing for at least 1 minute. A total recall time under 10 minutes is recommended. \n\nWhen you're ready, press SPACE to start listening to the story. ",
    font: 'Open Sans',
    units: undefined, 
    pos: [0, 0], height: 0.03,  wrapWidth: undefined, ori: 0.0,
    languageStyle: 'LTR',
    color: new util.Color('white'),  opacity: undefined,
    depth: 0.0 
  });
  
  practice_key = new core.Keyboard({psychoJS: psychoJS, clock: new util.Clock(), waitForStart: true});
  
  // Initialize components for Routine "Practice_Play"
  Practice_PlayClock = new util.Clock();
  // Run 'Begin Experiment' code from code
  tr = 0;
  function save_seg() {
      if (psychoJS.eventManager.getKeys("escape")) {
          exp.saveAsWideText(`data/${expInfo["participant"]}_segmentation_data.csv`);
          core.quit();
      }
  }
  
  practice_Stories = new sound.Sound({
      win: psychoJS.window,
      value: practicePath,
      secs: (- 1),
      });
  practice_Stories.setVolume(1.0);
  practice_text = new visual.TextStim({
    win: psychoJS.window,
    name: 'practice_text',
    text: '',
    font: 'Open Sans',
    units: undefined, 
    pos: [0, 0], height: 0.06,  wrapWidth: undefined, ori: 0.0,
    languageStyle: 'LTR',
    color: new util.Color('white'),  opacity: undefined,
    depth: -2.0 
  });
  
  practice_note = new visual.TextStim({
    win: psychoJS.window,
    name: 'practice_note',
    text: 'Please listen attentively to the story for later recall.',
    font: 'Open Sans',
    units: undefined, 
    pos: [0, (- 0.3)], height: 0.02,  wrapWidth: undefined, ori: 0.0,
    languageStyle: 'LTR',
    color: new util.Color('white'),  opacity: undefined,
    depth: -3.0 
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
    size: [0.1, 0.05],
    depth: -4
  });
  button.clock = new util.Clock();
  
  // Initialize components for Routine "Practice_free_recall"
  Practice_free_recallClock = new util.Clock();
  practice_fr = new visual.TextBox({
    win: psychoJS.window,
    name: 'practice_fr',
    text: '',
    placeholder: 'Type here...',
    font: 'Arial',
    pos: [0, 0], 
    letterHeight: 0.03,
    lineSpacing: 1.0,
    size: [1.2, 0.7],  units: undefined, 
    color: 'white', colorSpace: 'rgb',
    fillColor: undefined, borderColor: [(- 1.0), (- 1.0), (- 1.0)],
    languageStyle: 'LTR',
    bold: false, italic: false,
    opacity: undefined,
    padding: 0.02,
    alignment: 'top-left',
    overflow: 'visible',
    editable: true,
    multiline: true,
    anchor: 'center',
    depth: 0.0 
  });
  
  practcie_fr_end = new visual.ButtonStim({
    win: psychoJS.window,
    name: 'practcie_fr_end',
    text: 'End',
    fillColor: 'darkgrey',
    borderColor: null,
    color: 'white',
    colorSpace: 'rgb',
    pos: [0, (- 0.4)],
    letterHeight: 0.01,
    size: [0.1, 1],
    depth: -1
  });
  practcie_fr_end.clock = new util.Clock();
  
  free_recall_tip = new visual.TextStim({
    win: psychoJS.window,
    name: 'free_recall_tip',
    text: 'Please type what you remembered about the story in ANY ORDER. End button appears after 1 minute.',
    font: 'Open Sans',
    units: undefined, 
    pos: [0, 0.4], height: 0.02,  wrapWidth: undefined, ori: 0.0,
    languageStyle: 'LTR',
    color: new util.Color('white'),  opacity: undefined,
    depth: -2.0 
  });
  
  End_button = new visual.TextStim({
    win: psychoJS.window,
    name: 'End_button',
    text: 'End',
    font: 'Open Sans',
    units: undefined, 
    pos: [0, (- 0.43)], height: 0.02,  wrapWidth: undefined, ori: 0.0,
    languageStyle: 'LTR',
    color: new util.Color('white'),  opacity: undefined,
    depth: -3.0 
  });
  
  // Initialize components for Routine "Inst_of_Audio"
  Inst_of_AudioClock = new util.Clock();
  instruction = new visual.TextStim({
    win: psychoJS.window,
    name: 'instruction',
    text: "You’ve arrived at the main session of the experiment! The main story will be played for about 12 minutes. Please listen attentively to the story and memorize as much of the story as you can. After it ends, you will be automatically directed to the next page and can begin typing. When you are finished, you can press the button at the bottom of the screen to end the task.\n\nYou should be typing for at least 5 minutes. A total recall time under 30 minutes is recommended. \n\nWhen you're ready, press SPACE to start listening to the story. ",
    font: 'Open Sans',
    units: undefined, 
    pos: [0, 0], height: 0.03,  wrapWidth: undefined, ori: 0.0,
    languageStyle: 'LTR',
    color: new util.Color('white'),  opacity: undefined,
    depth: 0.0 
  });
  
  key_resp_inst = new core.Keyboard({psychoJS: psychoJS, clock: new util.Clock(), waitForStart: true});
  
  // Initialize components for Routine "Audio_Play"
  Audio_PlayClock = new util.Clock();
  // Run 'Begin Experiment' code from code_control
  var exp, tr;
  tr = 0;
  function save_seg() {
      if (psychoJS.eventManager.getKeys("escape")) {
          exp.saveAsWideText(`data/${expInfo["participant"]}_segmentation_data.csv`);
          core.quit();
      }
  }
  
  /*
  rdn = Math.random();
  if (rdn > .5) {
      storyPath = "resources/Scenario_49_male.mp3";
      }
  else {
      storyPath = "recources/Scenario_49_female.mp3";
      }
  console.log(rdn, storyPath);
  
  psychoJS._serverManager.prepareResources({'name': storyPath, 'path': storyPath});
  */
  plus_sign = new visual.TextStim({
    win: psychoJS.window,
    name: 'plus_sign',
    text: '',
    font: 'Open Sans',
    units: undefined, 
    pos: [0, 0], height: 0.06,  wrapWidth: undefined, ori: 0.0,
    languageStyle: 'LTR',
    color: new util.Color('white'),  opacity: undefined,
    depth: -1.0 
  });
  
  notes = new visual.TextStim({
    win: psychoJS.window,
    name: 'notes',
    text: 'Please listen attentively to the story for later recall.',
    font: 'Open Sans',
    units: undefined, 
    pos: [0, (- 0.3)], height: 0.02,  wrapWidth: undefined, ori: 0.0,
    languageStyle: 'LTR',
    color: new util.Color('white'),  opacity: undefined,
    depth: -2.0 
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
    size: [0.1, 0.05],
    depth: -3
  });
  button_2.clock = new util.Clock();
  
  Stories = new sound.Sound({
      win: psychoJS.window,
      value: storyPath,
      secs: (- 1),
      });
  Stories.setVolume(1.0);
  // Initialize components for Routine "free_recall"
  free_recallClock = new util.Clock();
  fr_textbox = new visual.TextBox({
    win: psychoJS.window,
    name: 'fr_textbox',
    text: '',
    placeholder: 'Type here...',
    font: 'Arial',
    pos: [0, 0], 
    letterHeight: 0.03,
    lineSpacing: 1.0,
    size: [1.2, 0.7],  units: undefined, 
    color: 'white', colorSpace: 'rgb',
    fillColor: undefined, borderColor: [(- 1.0), (- 1.0), (- 1.0)],
    languageStyle: 'LTR',
    bold: false, italic: false,
    opacity: undefined,
    padding: 0.02,
    alignment: 'top-left',
    overflow: 'visible',
    editable: true,
    multiline: true,
    anchor: 'center',
    depth: 0.0 
  });
  
  fr_end = new visual.ButtonStim({
    win: psychoJS.window,
    name: 'fr_end',
    text: 'End',
    fillColor: 'darkgrey',
    borderColor: null,
    color: 'white',
    colorSpace: 'rgb',
    pos: [0, (- 0.4)],
    letterHeight: 0.01,
    size: [0.1, 1],
    depth: -1
  });
  fr_end.clock = new util.Clock();
  
  free_recall_tip_2 = new visual.TextStim({
    win: psychoJS.window,
    name: 'free_recall_tip_2',
    text: 'Please type what you remembered about the story in ANY ORDER. End button appears after 5 minutes.',
    font: 'Open Sans',
    units: undefined, 
    pos: [0, 0.4], height: 0.02,  wrapWidth: undefined, ori: 0.0,
    languageStyle: 'LTR',
    color: new util.Color('white'),  opacity: undefined,
    depth: -2.0 
  });
  
  End_button_2 = new visual.TextStim({
    win: psychoJS.window,
    name: 'End_button_2',
    text: 'End',
    font: 'Open Sans',
    units: undefined, 
    pos: [0, (- 0.43)], height: 0.02,  wrapWidth: undefined, ori: 0.0,
    languageStyle: 'LTR',
    color: new util.Color('white'),  opacity: undefined,
    depth: -3.0 
  });
  
  // Initialize components for Routine "End"
  EndClock = new util.Clock();
  TY = new visual.TextStim({
    win: psychoJS.window,
    name: 'TY',
    text: 'Thank You Very Much! Please press the SPACE to complete the experiment. Your responses will be evaluated in a short period of time.',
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


var trials;
function trialsLoopBegin(trialsLoopScheduler, snapshot) {
  return async function() {
    TrialHandler.fromSnapshot(snapshot); // update internal variables (.thisN etc) of the loop
    
    // set up handler to look after randomisation of conditions etc
    trials = new TrialHandler({
      psychoJS: psychoJS,
      nReps: 1, method: TrialHandler.Method.SEQUENTIAL,
      extraInfo: expInfo, originPath: undefined,
      trialList: undefined,
      seed: undefined, name: 'trials'
    });
    psychoJS.experiment.addLoop(trials); // add the loop to the experiment
    currentLoop = trials;  // we're now the current loop
    
    // Schedule all the trials in the trialList:
    for (const thisTrial of trials) {
      snapshot = trials.getSnapshot();
      trialsLoopScheduler.add(importConditions(snapshot));
      trialsLoopScheduler.add(ConsentRoutineBegin(snapshot));
      trialsLoopScheduler.add(ConsentRoutineEachFrame());
      trialsLoopScheduler.add(ConsentRoutineEnd(snapshot));
      trialsLoopScheduler.add(Intro_RoutineRoutineBegin(snapshot));
      trialsLoopScheduler.add(Intro_RoutineRoutineEachFrame());
      trialsLoopScheduler.add(Intro_RoutineRoutineEnd(snapshot));
      trialsLoopScheduler.add(Instruction_PracticeRoutineBegin(snapshot));
      trialsLoopScheduler.add(Instruction_PracticeRoutineEachFrame());
      trialsLoopScheduler.add(Instruction_PracticeRoutineEnd(snapshot));
      trialsLoopScheduler.add(Practice_PlayRoutineBegin(snapshot));
      trialsLoopScheduler.add(Practice_PlayRoutineEachFrame());
      trialsLoopScheduler.add(Practice_PlayRoutineEnd(snapshot));
      trialsLoopScheduler.add(Practice_free_recallRoutineBegin(snapshot));
      trialsLoopScheduler.add(Practice_free_recallRoutineEachFrame());
      trialsLoopScheduler.add(Practice_free_recallRoutineEnd(snapshot));
      trialsLoopScheduler.add(Inst_of_AudioRoutineBegin(snapshot));
      trialsLoopScheduler.add(Inst_of_AudioRoutineEachFrame());
      trialsLoopScheduler.add(Inst_of_AudioRoutineEnd(snapshot));
      trialsLoopScheduler.add(Audio_PlayRoutineBegin(snapshot));
      trialsLoopScheduler.add(Audio_PlayRoutineEachFrame());
      trialsLoopScheduler.add(Audio_PlayRoutineEnd(snapshot));
      trialsLoopScheduler.add(free_recallRoutineBegin(snapshot));
      trialsLoopScheduler.add(free_recallRoutineEachFrame());
      trialsLoopScheduler.add(free_recallRoutineEnd(snapshot));
      trialsLoopScheduler.add(debriefingRoutineBegin(snapshot));
      trialsLoopScheduler.add(debriefingRoutineEachFrame());
      trialsLoopScheduler.add(debriefingRoutineEnd(snapshot));
      trialsLoopScheduler.add(demographicRoutineBegin(snapshot));
      trialsLoopScheduler.add(demographicRoutineEachFrame());
      trialsLoopScheduler.add(demographicRoutineEnd(snapshot));
      trialsLoopScheduler.add(EndRoutineBegin(snapshot));
      trialsLoopScheduler.add(EndRoutineEachFrame());
      trialsLoopScheduler.add(EndRoutineEnd(snapshot));
      trialsLoopScheduler.add(trialsLoopEndIteration(trialsLoopScheduler, snapshot));
    }
    
    return Scheduler.Event.NEXT;
  }
}


async function trialsLoopEnd() {
  // terminate loop
  psychoJS.experiment.removeLoop(trials);
  // update the current loop from the ExperimentHandler
  if (psychoJS.experiment._unfinishedLoops.length>0)
    currentLoop = psychoJS.experiment._unfinishedLoops.at(-1);
  else
    currentLoop = psychoJS.experiment;  // so we use addData from the experiment
  return Scheduler.Event.NEXT;
}


function trialsLoopEndIteration(scheduler, snapshot) {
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
var Consent;
var ConsentClock;
function ConsentRoutineBegin(snapshot) {
  return async function () {
    TrialHandler.fromSnapshot(snapshot); // ensure that .thisN vals are up to date
    
    //--- Prepare to start Routine 'Consent' ---
    t = 0;
    frameN = -1;
    continueRoutine = true; // until we're told otherwise
    //--- Starting Routine 'Consent' ---
    Consent = new visual.Survey({
        win: psychoJS.window,
        name: 'Consent',
        surveyId: '49b36877-5757-4988-a207-f4d531e92b4f',
    });
    ConsentClock = new util.Clock();
    Consent.setAutoDraw(true);
    Consent.status = PsychoJS.Status.STARTED;
    Consent.isFinished = false;
    Consent.tStart = t;  // (not accounting for frame time here)
    Consent.frameNStart = frameN;  // exact frame index
    return Scheduler.Event.NEXT;
  }
}


function ConsentRoutineEachFrame() {
  return async function () {
    t = ConsentClock.getTime();
    frameN = frameN + 1;  // number of completed frames (so 0 is the first frame)
    // if Consent is completed, move on
    if (Consent.isFinished) {
      Consent.setAutoDraw(false);
      Consent.status = PsychoJS.Status.FINISHED;
      // survey routines are not non-slip safe, so reset the non-slip timer
      routineTimer.reset();
      return Scheduler.Event.NEXT;
    }
    // check for quit (typically the Esc key)
    if (psychoJS.experiment.experimentEnded || psychoJS.eventManager.getKeys({keyList:['escape']}).length > 0) {
      return quitPsychoJS('The [Escape] key was pressed. Goodbye!', false);
    }
    return Scheduler.Event.FLIP_REPEAT;
  }
}


function ConsentRoutineEnd(snapshot) {
  return async function () {
    //--- Ending Routine 'Consent' ---
    // get data from Consent
    const ConsentResponse =  Consent.getResponse();
    function addRecursively(resp, name) {
        if (resp.constructor === Object) {
            // if resp is an object, add each part as a column
            for (let subquestion in resp) {
                addRecursively(resp[subquestion], `${name}.${subquestion}`);
            }
        } else {
            psychoJS.experiment.addData(name, resp);
        }
    }
    // recursively add survey responses
    addRecursively(ConsentResponse, 'Consent');
    await Consent.save();
    // Routines running outside a loop should always advance the datafile row
    if (currentLoop === psychoJS.experiment) {
      psychoJS.experiment.nextEntry(snapshot);
    }
    return Scheduler.Event.NEXT;
  }
}


var _Intro_key_allKeys;
var consentResult;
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
    psychoJS.experiment.addData('Intro_Routine.started', globalClock.getTime());
    Intro_key.keys = undefined;
    Intro_key.rt = undefined;
    _Intro_key_allKeys = [];
    consentResult = Consent.getResponse()["question2"];
    console.log(consentResult);
    if (consentResult === "item2") {
        psychoJS.quit({message: ' You can now leave the experiment and close the HIT.'});
        }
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
        Intro_key.duration = _Intro_key_allKeys[_Intro_key_allKeys.length - 1].duration;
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
    psychoJS.experiment.addData('Intro_Routine.stopped', globalClock.getTime());
    // update the trial handler
    if (currentLoop instanceof MultiStairHandler) {
      currentLoop.addResponse(Intro_key.corr, level);
    }
    psychoJS.experiment.addData('Intro_key.keys', Intro_key.keys);
    if (typeof Intro_key.keys !== 'undefined') {  // we had a response
        psychoJS.experiment.addData('Intro_key.rt', Intro_key.rt);
        psychoJS.experiment.addData('Intro_key.duration', Intro_key.duration);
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
    psychoJS.experiment.addData('Instruction_Practice.started', globalClock.getTime());
    practice_key.keys = undefined;
    practice_key.rt = undefined;
    _practice_key_allKeys = [];
    // keep track of which components have finished
    Instruction_PracticeComponents = [];
    Instruction_PracticeComponents.push(text);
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
    
    // *text* updates
    if (t >= 0.0 && text.status === PsychoJS.Status.NOT_STARTED) {
      // keep track of start time/frame for later
      text.tStart = t;  // (not accounting for frame time here)
      text.frameNStart = frameN;  // exact frame index
      
      text.setAutoDraw(true);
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
        practice_key.duration = _practice_key_allKeys[_practice_key_allKeys.length - 1].duration;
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
    psychoJS.experiment.addData('Instruction_Practice.stopped', globalClock.getTime());
    // update the trial handler
    if (currentLoop instanceof MultiStairHandler) {
      currentLoop.addResponse(practice_key.corr, level);
    }
    psychoJS.experiment.addData('practice_key.keys', practice_key.keys);
    if (typeof practice_key.keys !== 'undefined') {  // we had a response
        psychoJS.experiment.addData('practice_key.rt', practice_key.rt);
        psychoJS.experiment.addData('practice_key.duration', practice_key.duration);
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
var shape;
var count;
var keyPress;
var beginTP;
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
    psychoJS.experiment.addData('Practice_Play.started', globalClock.getTime());
    // Run 'Begin Routine' code from code
    counter = 0;
    space_press = false;
    timer = new util.Clock();
    all_timer = new util.Clock();
    all_timer.reset();
    shape = "resources/empty.png";
    count = new util.CountdownTimer(0);
    psychoJS.eventManager.clearEvents({"eventType": "keyboard"});
    keyPress = [];
    beginTP = -1;
    timer.reset();
    practice_Stories.setVolume(1.0);
    // reset button to account for continued clicks & clear times on/off
    button.reset()
    // keep track of which components have finished
    Practice_PlayComponents = [];
    Practice_PlayComponents.push(practice_Stories);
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
    // Run 'Each Frame' code from code
    if (beginTP === -1) {
        psychoJS.experiment.addData('Practice_start_time',timer.getTime());
        beginTP = 1;
    }
    current_time = timer.getTime();
    //keys = psychoJS.eventManager.getKeys("space");
    keys = '';
    if ((count.getTime() > 0)) {
        shape = "";
    } else {
        shape = "+";
        if (keys.includes("space")) {
            console.log(keys);
            count = new util.CountdownTimer(0.3);
            /*exp.addData("Trial", tr);
            exp.addData("Time", all_timer.getTime());
            exp.nextEntry();*/
            keyPress.push(timer.getTime());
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
    
    if (practice_text.status === PsychoJS.Status.STARTED){ // only update if being drawn
      practice_text.setText(shape, false);
    }
    
    // *practice_text* updates
    if (t >= 0.0 && practice_text.status === PsychoJS.Status.NOT_STARTED) {
      // keep track of start time/frame for later
      practice_text.tStart = t;  // (not accounting for frame time here)
      practice_text.frameNStart = frameN;  // exact frame index
      
      practice_text.setAutoDraw(true);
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
    psychoJS.experiment.addData('Practice_Play.stopped', globalClock.getTime());
    // Run 'End Routine' code from code
    tr += 1;
    psychoJS.experiment.addData('keyPress_Practice',keyPress)
    practice_Stories.stop();  // ensure sound has stopped at end of Routine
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


var Practice_free_recallComponents;
function Practice_free_recallRoutineBegin(snapshot) {
  return async function () {
    TrialHandler.fromSnapshot(snapshot); // ensure that .thisN vals are up to date
    
    //--- Prepare to start Routine 'Practice_free_recall' ---
    t = 0;
    Practice_free_recallClock.reset(); // clock
    frameN = -1;
    continueRoutine = true; // until we're told otherwise
    // update component parameters for each repeat
    psychoJS.experiment.addData('Practice_free_recall.started', globalClock.getTime());
    practice_fr.setText('');
    practice_fr.refresh();
    // reset practcie_fr_end to account for continued clicks & clear times on/off
    practcie_fr_end.reset()
    // keep track of which components have finished
    Practice_free_recallComponents = [];
    Practice_free_recallComponents.push(practice_fr);
    Practice_free_recallComponents.push(practcie_fr_end);
    Practice_free_recallComponents.push(free_recall_tip);
    Practice_free_recallComponents.push(End_button);
    
    for (const thisComponent of Practice_free_recallComponents)
      if ('status' in thisComponent)
        thisComponent.status = PsychoJS.Status.NOT_STARTED;
    return Scheduler.Event.NEXT;
  }
}


var input_text;
function Practice_free_recallRoutineEachFrame() {
  return async function () {
    //--- Loop for each frame of Routine 'Practice_free_recall' ---
    // get current time
    t = Practice_free_recallClock.getTime();
    frameN = frameN + 1;// number of completed frames (so 0 is the first frame)
    // update/draw components on each frame
    
    // *practice_fr* updates
    if (t >= 0.0 && practice_fr.status === PsychoJS.Status.NOT_STARTED) {
      // keep track of start time/frame for later
      practice_fr.tStart = t;  // (not accounting for frame time here)
      practice_fr.frameNStart = frameN;  // exact frame index
      
      practice_fr.setAutoDraw(true);
    }
    
    
    // *practcie_fr_end* updates
    if (t >= 60 && practcie_fr_end.status === PsychoJS.Status.NOT_STARTED) {
      // keep track of start time/frame for later
      practcie_fr_end.tStart = t;  // (not accounting for frame time here)
      practcie_fr_end.frameNStart = frameN;  // exact frame index
      
      practcie_fr_end.setAutoDraw(true);
    }
    
    if (practcie_fr_end.status === PsychoJS.Status.STARTED) {
      // check whether practcie_fr_end has been pressed
      if (practcie_fr_end.isClicked) {
        if (!practcie_fr_end.wasClicked) {
          // store time of first click
          practcie_fr_end.timesOn.push(practcie_fr_end.clock.getTime());
          practcie_fr_end.numClicks += 1;
          // store time clicked until
          practcie_fr_end.timesOff.push(practcie_fr_end.clock.getTime());
        } else {
          // update time clicked until;
          practcie_fr_end.timesOff[practcie_fr_end.timesOff.length - 1] = practcie_fr_end.clock.getTime();
        }
        if (!practcie_fr_end.wasClicked) {
          // end routine when practcie_fr_end is clicked
          continueRoutine = false;
          
        }
        // if practcie_fr_end is still clicked next frame, it is not a new click
        practcie_fr_end.wasClicked = true;
      } else {
        // if practcie_fr_end is clicked next frame, it is a new click
        practcie_fr_end.wasClicked = false;
      }
    } else {
      // keep clock at 0 if practcie_fr_end hasn't started / has finished
      practcie_fr_end.clock.reset();
      // if practcie_fr_end is clicked next frame, it is a new click
      practcie_fr_end.wasClicked = false;
    }
    
    // *free_recall_tip* updates
    if (t >= 0.0 && free_recall_tip.status === PsychoJS.Status.NOT_STARTED) {
      // keep track of start time/frame for later
      free_recall_tip.tStart = t;  // (not accounting for frame time here)
      free_recall_tip.frameNStart = frameN;  // exact frame index
      
      free_recall_tip.setAutoDraw(true);
    }
    
    
    // *End_button* updates
    if (t >= 60 && End_button.status === PsychoJS.Status.NOT_STARTED) {
      // keep track of start time/frame for later
      End_button.tStart = t;  // (not accounting for frame time here)
      End_button.frameNStart = frameN;  // exact frame index
      
      End_button.setAutoDraw(true);
    }
    
    // Run 'Each Frame' code from code_2
    input_text = practice_fr.text;
    keys = psychoJS.eventManager.getKeys("return");
    if ((keys.length > 0)) {
        input_text += "\n";
        practice_fr.setText(input_text);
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
    for (const thisComponent of Practice_free_recallComponents)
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


function Practice_free_recallRoutineEnd(snapshot) {
  return async function () {
    //--- Ending Routine 'Practice_free_recall' ---
    for (const thisComponent of Practice_free_recallComponents) {
      if (typeof thisComponent.setAutoDraw === 'function') {
        thisComponent.setAutoDraw(false);
      }
    }
    psychoJS.experiment.addData('Practice_free_recall.stopped', globalClock.getTime());
    psychoJS.experiment.addData('practice_fr.text',practice_fr.text)
    psychoJS.experiment.addData('practcie_fr_end.numClicks', practcie_fr_end.numClicks);
    psychoJS.experiment.addData('practcie_fr_end.timesOn', practcie_fr_end.timesOn);
    psychoJS.experiment.addData('practcie_fr_end.timesOff', practcie_fr_end.timesOff);
    // the Routine "Practice_free_recall" was not non-slip safe, so reset the non-slip timer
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
    psychoJS.experiment.addData('Inst_of_Audio.started', globalClock.getTime());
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
        key_resp_inst.duration = _key_resp_inst_allKeys[_key_resp_inst_allKeys.length - 1].duration;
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
    psychoJS.experiment.addData('Inst_of_Audio.stopped', globalClock.getTime());
    // update the trial handler
    if (currentLoop instanceof MultiStairHandler) {
      currentLoop.addResponse(key_resp_inst.corr, level);
    }
    psychoJS.experiment.addData('key_resp_inst.keys', key_resp_inst.keys);
    if (typeof key_resp_inst.keys !== 'undefined') {  // we had a response
        psychoJS.experiment.addData('key_resp_inst.rt', key_resp_inst.rt);
        psychoJS.experiment.addData('key_resp_inst.duration', key_resp_inst.duration);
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
    psychoJS.experiment.addData('Audio_Play.started', globalClock.getTime());
    // Run 'Begin Routine' code from code_control
    counter = 0;
    space_press = false;
    timer = new util.Clock();
    all_timer = new util.Clock();
    all_timer.reset();
    count = new util.CountdownTimer(0);
    psychoJS.eventManager.clearEvents({"eventType": "keyboard"});
    keyPress = [];
    beginTP = -1;
    timer.reset();
    
    // reset button_2 to account for continued clicks & clear times on/off
    button_2.reset()
    Stories.setVolume(1.0);
    // keep track of which components have finished
    Audio_PlayComponents = [];
    Audio_PlayComponents.push(plus_sign);
    Audio_PlayComponents.push(notes);
    Audio_PlayComponents.push(button_2);
    Audio_PlayComponents.push(Stories);
    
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
    // Run 'Each Frame' code from code_control
    /*if (psychoJS.eventManager.getKeys("escape")) {
        exp.saveAsWideText(`data/sub-${expInfo["participant"]}/${expInfo["participant"]}_segmentation_data.csv`);
        core.quit();
    }*/
    if (beginTP === -1) {
        psychoJS.experiment.addData('Experiment_start_time',timer.getTime());
        beginTP = 1;
    }
    current_time = timer.getTime();
    //keys = psychoJS.eventManager.getKeys("space");
    keys = '';
    if ((count.getTime() > 0)) {
        shape = "";
    } else {
        shape = "+";
        if (keys.includes("space")) {
            console.log(keys);
            count = new util.CountdownTimer(0.3);
            /*exp.addData("Trial", tr);
            exp.addData("Time", all_timer.getTime());
            exp.nextEntry();*/
            keyPress.push(timer.getTime());
        }
    }
    if ((Stories.status === PsychoJS.Status.FINISHED)) {
        continueRoutine = false;
    }
    
    
    if (plus_sign.status === PsychoJS.Status.STARTED){ // only update if being drawn
      plus_sign.setText(shape, false);
    }
    
    // *plus_sign* updates
    if (t >= 0.0 && plus_sign.status === PsychoJS.Status.NOT_STARTED) {
      // keep track of start time/frame for later
      plus_sign.tStart = t;  // (not accounting for frame time here)
      plus_sign.frameNStart = frameN;  // exact frame index
      
      plus_sign.setAutoDraw(true);
    }
    
    
    // *notes* updates
    if (t >= 0.0 && notes.status === PsychoJS.Status.NOT_STARTED) {
      // keep track of start time/frame for later
      notes.tStart = t;  // (not accounting for frame time here)
      notes.frameNStart = frameN;  // exact frame index
      
      notes.setAutoDraw(true);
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
    psychoJS.experiment.addData('Audio_Play.stopped', globalClock.getTime());
    // Run 'End Routine' code from code_control
    tr += 1;
    psychoJS.experiment.addData('keyPress_Experiment',keyPress);
    
    
    psychoJS.experiment.addData('button_2.numClicks', button_2.numClicks);
    psychoJS.experiment.addData('button_2.timesOn', button_2.timesOn);
    psychoJS.experiment.addData('button_2.timesOff', button_2.timesOff);
    Stories.stop();  // ensure sound has stopped at end of Routine
    // the Routine "Audio_Play" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset();
    
    // Routines running outside a loop should always advance the datafile row
    if (currentLoop === psychoJS.experiment) {
      psychoJS.experiment.nextEntry(snapshot);
    }
    return Scheduler.Event.NEXT;
  }
}


var free_recallComponents;
function free_recallRoutineBegin(snapshot) {
  return async function () {
    TrialHandler.fromSnapshot(snapshot); // ensure that .thisN vals are up to date
    
    //--- Prepare to start Routine 'free_recall' ---
    t = 0;
    free_recallClock.reset(); // clock
    frameN = -1;
    continueRoutine = true; // until we're told otherwise
    // update component parameters for each repeat
    psychoJS.experiment.addData('free_recall.started', globalClock.getTime());
    fr_textbox.setText('');
    fr_textbox.refresh();
    // reset fr_end to account for continued clicks & clear times on/off
    fr_end.reset()
    // keep track of which components have finished
    free_recallComponents = [];
    free_recallComponents.push(fr_textbox);
    free_recallComponents.push(fr_end);
    free_recallComponents.push(free_recall_tip_2);
    free_recallComponents.push(End_button_2);
    
    for (const thisComponent of free_recallComponents)
      if ('status' in thisComponent)
        thisComponent.status = PsychoJS.Status.NOT_STARTED;
    return Scheduler.Event.NEXT;
  }
}


function free_recallRoutineEachFrame() {
  return async function () {
    //--- Loop for each frame of Routine 'free_recall' ---
    // get current time
    t = free_recallClock.getTime();
    frameN = frameN + 1;// number of completed frames (so 0 is the first frame)
    // update/draw components on each frame
    
    // *fr_textbox* updates
    if (t >= 0.0 && fr_textbox.status === PsychoJS.Status.NOT_STARTED) {
      // keep track of start time/frame for later
      fr_textbox.tStart = t;  // (not accounting for frame time here)
      fr_textbox.frameNStart = frameN;  // exact frame index
      
      fr_textbox.setAutoDraw(true);
    }
    
    
    // *fr_end* updates
    if (t >= 300 && fr_end.status === PsychoJS.Status.NOT_STARTED) {
      // keep track of start time/frame for later
      fr_end.tStart = t;  // (not accounting for frame time here)
      fr_end.frameNStart = frameN;  // exact frame index
      
      fr_end.setAutoDraw(true);
    }
    
    if (fr_end.status === PsychoJS.Status.STARTED) {
      // check whether fr_end has been pressed
      if (fr_end.isClicked) {
        if (!fr_end.wasClicked) {
          // store time of first click
          fr_end.timesOn.push(fr_end.clock.getTime());
          fr_end.numClicks += 1;
          // store time clicked until
          fr_end.timesOff.push(fr_end.clock.getTime());
        } else {
          // update time clicked until;
          fr_end.timesOff[fr_end.timesOff.length - 1] = fr_end.clock.getTime();
        }
        if (!fr_end.wasClicked) {
          // end routine when fr_end is clicked
          continueRoutine = false;
          
        }
        // if fr_end is still clicked next frame, it is not a new click
        fr_end.wasClicked = true;
      } else {
        // if fr_end is clicked next frame, it is a new click
        fr_end.wasClicked = false;
      }
    } else {
      // keep clock at 0 if fr_end hasn't started / has finished
      fr_end.clock.reset();
      // if fr_end is clicked next frame, it is a new click
      fr_end.wasClicked = false;
    }
    
    // *free_recall_tip_2* updates
    if (t >= 0.0 && free_recall_tip_2.status === PsychoJS.Status.NOT_STARTED) {
      // keep track of start time/frame for later
      free_recall_tip_2.tStart = t;  // (not accounting for frame time here)
      free_recall_tip_2.frameNStart = frameN;  // exact frame index
      
      free_recall_tip_2.setAutoDraw(true);
    }
    
    
    // *End_button_2* updates
    if (t >= 300 && End_button_2.status === PsychoJS.Status.NOT_STARTED) {
      // keep track of start time/frame for later
      End_button_2.tStart = t;  // (not accounting for frame time here)
      End_button_2.frameNStart = frameN;  // exact frame index
      
      End_button_2.setAutoDraw(true);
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
    for (const thisComponent of free_recallComponents)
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


function free_recallRoutineEnd(snapshot) {
  return async function () {
    //--- Ending Routine 'free_recall' ---
    for (const thisComponent of free_recallComponents) {
      if (typeof thisComponent.setAutoDraw === 'function') {
        thisComponent.setAutoDraw(false);
      }
    }
    psychoJS.experiment.addData('free_recall.stopped', globalClock.getTime());
    psychoJS.experiment.addData('fr_textbox.text',fr_textbox.text)
    psychoJS.experiment.addData('fr_end.numClicks', fr_end.numClicks);
    psychoJS.experiment.addData('fr_end.timesOn', fr_end.timesOn);
    psychoJS.experiment.addData('fr_end.timesOff', fr_end.timesOff);
    // the Routine "free_recall" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset();
    
    // Routines running outside a loop should always advance the datafile row
    if (currentLoop === psychoJS.experiment) {
      psychoJS.experiment.nextEntry(snapshot);
    }
    return Scheduler.Event.NEXT;
  }
}


var debriefing;
var debriefingClock;
function debriefingRoutineBegin(snapshot) {
  return async function () {
    TrialHandler.fromSnapshot(snapshot); // ensure that .thisN vals are up to date
    
    //--- Prepare to start Routine 'debriefing' ---
    t = 0;
    frameN = -1;
    continueRoutine = true; // until we're told otherwise
    //--- Starting Routine 'debriefing' ---
    debriefing = new visual.Survey({
        win: psychoJS.window,
        name: 'debriefing',
        surveyId: 'a2ce853a-5bda-4b2d-b126-a51c3e4aa186',
    });
    debriefingClock = new util.Clock();
    debriefing.setAutoDraw(true);
    debriefing.status = PsychoJS.Status.STARTED;
    debriefing.isFinished = false;
    debriefing.tStart = t;  // (not accounting for frame time here)
    debriefing.frameNStart = frameN;  // exact frame index
    return Scheduler.Event.NEXT;
  }
}


function debriefingRoutineEachFrame() {
  return async function () {
    t = debriefingClock.getTime();
    frameN = frameN + 1;  // number of completed frames (so 0 is the first frame)
    // if debriefing is completed, move on
    if (debriefing.isFinished) {
      debriefing.setAutoDraw(false);
      debriefing.status = PsychoJS.Status.FINISHED;
      // survey routines are not non-slip safe, so reset the non-slip timer
      routineTimer.reset();
      return Scheduler.Event.NEXT;
    }
    // check for quit (typically the Esc key)
    if (psychoJS.experiment.experimentEnded || psychoJS.eventManager.getKeys({keyList:['escape']}).length > 0) {
      return quitPsychoJS('The [Escape] key was pressed. Goodbye!', false);
    }
    return Scheduler.Event.FLIP_REPEAT;
  }
}


function debriefingRoutineEnd(snapshot) {
  return async function () {
    //--- Ending Routine 'debriefing' ---
    // get data from debriefing
    const debriefingResponse =  debriefing.getResponse();
    function addRecursively(resp, name) {
        if (resp.constructor === Object) {
            // if resp is an object, add each part as a column
            for (let subquestion in resp) {
                addRecursively(resp[subquestion], `${name}.${subquestion}`);
            }
        } else {
            psychoJS.experiment.addData(name, resp);
        }
    }
    // recursively add survey responses
    addRecursively(debriefingResponse, 'debriefing');
    await debriefing.save();
    // Routines running outside a loop should always advance the datafile row
    if (currentLoop === psychoJS.experiment) {
      psychoJS.experiment.nextEntry(snapshot);
    }
    return Scheduler.Event.NEXT;
  }
}


var demographic;
var demographicClock;
function demographicRoutineBegin(snapshot) {
  return async function () {
    TrialHandler.fromSnapshot(snapshot); // ensure that .thisN vals are up to date
    
    //--- Prepare to start Routine 'demographic' ---
    t = 0;
    frameN = -1;
    continueRoutine = true; // until we're told otherwise
    //--- Starting Routine 'demographic' ---
    demographic = new visual.Survey({
        win: psychoJS.window,
        name: 'demographic',
        surveyId: 'b3e5f6f5-a8a8-4a8a-92ec-7c9eba445ac4',
    });
    demographicClock = new util.Clock();
    demographic.setAutoDraw(true);
    demographic.status = PsychoJS.Status.STARTED;
    demographic.isFinished = false;
    demographic.tStart = t;  // (not accounting for frame time here)
    demographic.frameNStart = frameN;  // exact frame index
    return Scheduler.Event.NEXT;
  }
}


function demographicRoutineEachFrame() {
  return async function () {
    t = demographicClock.getTime();
    frameN = frameN + 1;  // number of completed frames (so 0 is the first frame)
    // if demographic is completed, move on
    if (demographic.isFinished) {
      demographic.setAutoDraw(false);
      demographic.status = PsychoJS.Status.FINISHED;
      // survey routines are not non-slip safe, so reset the non-slip timer
      routineTimer.reset();
      return Scheduler.Event.NEXT;
    }
    // check for quit (typically the Esc key)
    if (psychoJS.experiment.experimentEnded || psychoJS.eventManager.getKeys({keyList:['escape']}).length > 0) {
      return quitPsychoJS('The [Escape] key was pressed. Goodbye!', false);
    }
    return Scheduler.Event.FLIP_REPEAT;
  }
}


function demographicRoutineEnd(snapshot) {
  return async function () {
    //--- Ending Routine 'demographic' ---
    // get data from demographic
    const demographicResponse =  demographic.getResponse();
    function addRecursively(resp, name) {
        if (resp.constructor === Object) {
            // if resp is an object, add each part as a column
            for (let subquestion in resp) {
                addRecursively(resp[subquestion], `${name}.${subquestion}`);
            }
        } else {
            psychoJS.experiment.addData(name, resp);
        }
    }
    // recursively add survey responses
    addRecursively(demographicResponse, 'demographic');
    await demographic.save();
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
    psychoJS.experiment.addData('End.started', globalClock.getTime());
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
    if (t >= 2 && end_key.status === PsychoJS.Status.NOT_STARTED) {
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
        end_key.duration = _end_key_allKeys[_end_key_allKeys.length - 1].duration;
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
    psychoJS.experiment.addData('End.stopped', globalClock.getTime());
    // update the trial handler
    if (currentLoop instanceof MultiStairHandler) {
      currentLoop.addResponse(end_key.corr, level);
    }
    psychoJS.experiment.addData('end_key.keys', end_key.keys);
    if (typeof end_key.keys !== 'undefined') {  // we had a response
        psychoJS.experiment.addData('end_key.rt', end_key.rt);
        psychoJS.experiment.addData('end_key.duration', end_key.duration);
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
