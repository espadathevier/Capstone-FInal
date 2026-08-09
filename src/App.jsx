import { useCallback, useEffect, useState } from "react";
import AuthPage from "./AuthPage";
import ProfilePage from "./ProfilePage";
import NutritionPage from "./NutritionPage";
// import WorkoutSuggestionsPage from "./WorkoutSuggestionsPage";
import WorkoutSuggestionsPage2 from "./WorkoutSuggestionsPage2";
import AIChatbot1 from "./AIChatbot1"


import {
  Activity,
  ArrowRight,
  BrainCircuit,
  Dumbbell,
  LockKeyhole,
  Mail,
  LogOut,
  Play,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Target,
} from "lucide-react";

const workoutBlocks = [
  ["Warm-up", "8 min mobility", "Shoulders, hips, light cardio"],
  ["Strength", "4 exercises", "Dumbbell press, rows, split squats"],
  ["Technique", "Form focus", "Controlled tempo and full range"],
  ["Cooldown", "6 min recovery", "Breathing and hamstring stretch"],
];

const macroItems = [
  ["Protein", "145g", "On target", "protein"],
  ["Carbs", "210g", "32g left", "carbs"],
  ["Water", "2.1L", "900ml left", "water"],
];

const goals = [
  ["Workout streak", "4 days", "consistency"],
  ["Weekly volume", "+8%", "progression"],
  ["Sleep score", "78", "recovery"],
];

const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

function getDisplayName(user) {
  const displayName = user?.display_name?.trim();
  return displayName || user?.email?.split("@")[0] || "Member";
}

function getInitials(user) {
  return getDisplayName(user)
    .split(/\s+/)
    .slice(0, 2)
    .map((part) => part[0]?.toUpperCase())
    .join("");
}

async function fetchProfile(token) {
  const response = await fetch(`${API_BASE}/profile`, {
    headers: { Authorization: `Bearer ${token}` },
  });

  if (!response.ok) {
    const error = new Error("We couldn't verify your account. Please sign in again.");
    error.status = response.status;
    throw error;
  }

  return response.json();
}

function Header({  
  activeView,
  isAuthenticated,
  user,
  onShowHome,
  onShowLogin,
  onShowProfile,
  onShowNutrition,
  onShowWorkouts2,
  onSignOut, 
}) {
    return (
    <header className="topbar">
     <button className="brand brandButton" type="button" onClick={onShowHome}>
        <span className="brandMark">GX</span>
        <span>GymXP</span>
      </button>

      {isAuthenticated ? <nav className="navTabs" aria-label="Main navigation">
         <button
          className={activeView === "home" ? "active" : ""}
          type="button"
          onClick={onShowHome}
        >
          Today
        </button>
        <button
          className={activeView === "workouts2" ? "active" : ""}
          type="button"
          onClick={onShowWorkouts2}
        >
          Workouts
        </button>
        <button
          className={activeView === "nutrition" ? "active" : ""}
          type="button"
          onClick={onShowNutrition}
        >
          Nutrition
        </button>
        <button
          className={activeView === "profile" ? "active" : ""}
          type="button"
          onClick={onShowProfile}
        >
          Profile
        </button>
      </nav> : <span aria-hidden="true" />}

      {isAuthenticated ? (
        <div className="accountActions">
          <button className="profileChip" type="button" onClick={onShowProfile}>
            <span className="avatar">{getInitials(user)}</span>
            <span>{getDisplayName(user)}</span>
          </button>
          <button className="secondaryBtn signOutBtn" type="button" onClick={onSignOut}>
            <LogOut size={17} />
            <span>Sign out</span>
          </button>
        </div>
      ) : (
        <button
          className={`profileChip loginChip ${activeView === "login" ? "active" : ""}`}
          type="button"
          onClick={onShowLogin}
        >
          <span className="avatar">GX</span>
          <span>Sign in</span>
        </button>
      )}
    </header>
  );
}

function TodayPlan({ user }) {
  const workoutTitles = {
    "Build strength": "Full body strength",
    "Lean muscle": "Upper body hypertrophy",
    "Lose weight": "Full body conditioning",
    "Improve endurance": "Cardio endurance",
  };

  return (
    <section className="panel planPanel">
      <div className="panelHeader">
        <div>
          <p className="eyebrow">AI workout preview</p>
          <h1>{workoutTitles[user.goal] || "Personalized training session"}</h1>
        </div>
        <span className="statusPill">Adapted today</span>
      </div>

      <div className="heroMedia">
        <img
          src="https://images.unsplash.com/photo-1517838277536-f5f99be501cd?auto=format&fit=crop&w=1100&q=80"
          alt="Person training with dumbbells"
        />
        <div className="heroOverlay">
          <strong>{user.session_length || 45} min</strong>
          <span>{user.equipment || "Flexible equipment"}</span>
        </div>
      </div>

      <div className="planMeta">
        <span>
          <Target size={18} /> {user.goal || "Your goal"}
        </span>
        <span>
          <Activity size={18} /> {user.experience || "Beginner"}
        </span>
        <span>
          <ShieldCheck size={18} /> {user.constraints?.trim() ? "Constraints included" : "No restrictions noted"}
        </span>
      </div>

      <div className="actionRow">
        <button className="primaryBtn" type="button">
          <Play size={18} /> <span>Start plan</span>
        </button>
        <button className="secondaryBtn" type="button">
          <SlidersHorizontal size={18} /> <span>Adjust</span>
        </button>
      </div>
    </section>
  );
}

function WorkoutList() {
  return (
    <section className="panel">
      <div className="sectionTitle">
        <h2>Workout flow</h2>
        <span>Today</span>
      </div>

      <div className="workoutList">
        {workoutBlocks.map(([title, metric, detail], index) => (
          <article className="workoutItem" key={title}>
            <span className="stepNumber">0{index + 1}</span>
            <div>
              <h3>{title}</h3>
              <p>{detail}</p>
            </div>
            <strong>{metric}</strong>
          </article>
        ))}
      </div>
    </section>
  );
}

function CoachNote({ user }) {
  return (
    <section className="coachPanel">
      <div className="coachIcon">
        <Sparkles size={24} />
      </div>
      <div>
        <h2>Why this plan</h2>
        <p>
          This preview reflects your {user.goal?.toLowerCase() || "training goal"},{" "}
          {user.experience?.toLowerCase() || "current experience"} level, and{" "}
          {user.equipment?.toLowerCase() || "available equipment"}.
          {user.constraints?.trim() && ` It also accounts for: ${user.constraints.trim()}`}
        </p>
      </div>
    </section>
  );
}

function StatStrip({ user }) {
  const profileStats = [
    ["Weekly workouts", `${user.days_per_week || 4} days`, "consistency"],
    ["Session length", `${user.session_length || 45} min`, "progression"],
    ["Experience", user.experience || "Beginner", "recovery"],
  ];

  return (
    <section className="statStrip" aria-label="Profile summary">
      {profileStats.map(([label, value, tone]) => (
        <article className={`stat ${tone}`} key={label}>
          <span>{label}</span>
          <strong>{value}</strong>
        </article>
      ))}
    </section>
  );
}

function NutritionPanel({ user }) {
  const nutritionItems = [
    ["Diet pattern", user.diet_pattern || "Omnivore", "Your preference", "protein"],
    ["Macro focus", user.macro_focus || "Balanced", "Plan emphasis", "carbs"],
    ["Meals per day", user.meals_per_day || "3", "Daily schedule", "fat"],
  ];

  return (
    <section className="panel">
      <div className="sectionTitle">
        <h2>Nutrition targets</h2>
        <span>Daily</span>
      </div>

      <div className="macroList">
        {nutritionItems.map(([label, value, helper, type]) => (
          <div className="macroRow" key={label}>
            <span className={`macroDot ${type}`} />
            <div>
              <strong>{label}</strong>
              <small>{helper}</small>
            </div>
            <b>{value}</b>
          </div>
        ))}
      </div>
    </section>
  );
}

function ProfilePanel({ user, onShowProfile }) {
  const goal = user.goal || "Your training goal";
  const equipment = user.equipment || "Flexible equipment";
  const sessions = user.days_per_week || 4;
  const sessionLength = user.session_length || 45;
  const completionFields = [
    user.display_name,
    user.age,
    user.height_cm,
    user.weight_kg,
    user.goal,
    user.experience,
    user.equipment,
    user.diet_pattern,
    user.macro_focus,
  ];
  const completion = Math.round(
    (completionFields.filter((value) => value !== null && value !== undefined && value !== "").length /
      completionFields.length) *
      100,
  );

  return (
    <section className="panel profilePanel">
      <div className="sectionTitle">
        <h2>Goal profile</h2>
        <button className="textButton" type="button" onClick={onShowProfile}>
          Edit
        </button>
      </div>

      <div className="goalMeter">
        <div className="ring">{completion}%</div>
        <div>
          <strong>{goal}</strong>
          <p>
            {sessions} workouts weekly, {equipment.toLowerCase()},{" "}
            {user.constraints?.trim() || "with no movement restrictions currently noted"}
          </p>
        </div>
      </div>

      <div className="tags">
        <span>{equipment}</span>
        <span>{user.macro_focus || "Balanced nutrition"}</span>
        <span>{sessionLength} min sessions</span>
      </div>
    </section>
  );
}



function App() {
  const storedToken = localStorage.getItem("userToken");
  const [activeView, setActiveView] = useState(storedToken ? "home" : "login");
  const [authStatus, setAuthStatus] = useState(storedToken ? "checking" : "anonymous");
  const [user, setUser] = useState(null);
  const [profileRefreshKey, setProfileRefreshKey] = useState(0);
  const [nutritionRefreshKey, setNutritionRefreshKey] = useState(0);

  const signOut = useCallback(() => {
    localStorage.removeItem("userToken");
    setUser(null);
    setAuthStatus("anonymous");
    setActiveView("login");
  }, []);

  useEffect(() => {
    const token = localStorage.getItem("userToken");
    if (!token) return;

    let cancelled = false;
    fetchProfile(token)
      .then((profile) => {
        if (cancelled) return;
        setUser(profile);
        setAuthStatus("authenticated");
      })
      .catch(() => {
        if (!cancelled) signOut();
      });

    return () => {
      cancelled = true;
    };
  }, [signOut]);

  const handleAuthenticated = async (token) => {
    const profile = await fetchProfile(token);
    localStorage.setItem("userToken", token);
    setUser(profile);
    setAuthStatus("authenticated");
    setActiveView("home");
  };

  const handleChatProfileUpdated = useCallback(async () => {
    const token = localStorage.getItem("userToken");
    if (!token) return;
    try {
      setUser(await fetchProfile(token));
      setProfileRefreshKey((key) => key + 1);
    } catch {
      signOut();
    }
  }, [signOut]);

  const handleChatNutritionPlanUpdated = useCallback(() => {
    setNutritionRefreshKey((key) => key + 1);
    setActiveView("nutrition");
  }, []);

  const showProtectedView = (view) => {
    setActiveView(authStatus === "authenticated" ? view : "login");
  };
  
  const showHome = () => setActiveView("home");
  const showLogin = () => setActiveView("login");
  const showProfile = () => setActiveView("profile");
  const showNutrition = () => setActiveView("nutrition");
  const showWorkouts2 = () => setActiveView("workouts2");

  const hour = new Date().getHours();
  const greeting = hour < 12 ? "Good morning" : hour < 18 ? "Good afternoon" : "Good evening";
  const displayName = getDisplayName(user);

  return (
    <main className="appShell">
      <Header
        activeView={activeView}
        isAuthenticated={authStatus === "authenticated"}
        user={user}
        onShowHome={showHome}
        onShowLogin={showLogin}
        onShowProfile={showProfile}
        onShowNutrition={showNutrition}
        onShowWorkouts2={showWorkouts2}
        onSignOut={signOut}
      />

      {authStatus === "checking" ? (
        <section className="panel profilePage profileEmpty" aria-live="polite">
          <p className="profileLoading">Checking your session...</p>
        </section>
      ) : authStatus !== "authenticated" ? (
        <AuthPage onAuthenticated={handleAuthenticated} />
      ) : activeView === "profile" ? (
        <ProfilePage
          key={profileRefreshKey}
          onShowLogin={showLogin}
          onAuthExpired={signOut}
          onProfileUpdated={setUser}
        />
      ) : activeView === "nutrition" ? (
        <NutritionPage key={nutritionRefreshKey} onShowLogin={showLogin} onAuthExpired={signOut} />
      ) : activeView === "workouts2" ? (
        <WorkoutSuggestionsPage2 onAuthExpired={signOut} />
      ) : (
        <div className="dashboard">
          <div className="mainColumn">
            <div className="welcome">
              <p className="eyebrow">Your GymXP dashboard</p>
              <h1>{greeting}, {displayName}</h1>
              <p>
                Your {user.goal?.toLowerCase() || "training"} plan is tuned for{" "}
                {user.equipment?.toLowerCase() || "your available equipment"},{" "}
                {user.session_length || 45}-minute sessions, and {user.days_per_week || 4}{" "}
                workouts each week.
              </p>
            </div>

            <TodayPlan user={user} />
            <WorkoutList />
          </div>

          <aside className="sideColumn">
            <StatStrip user={user} />
            <CoachNote user={user} />
            <ProfilePanel user={user} onShowProfile={showProfile} />
            <NutritionPanel user={user} />
          </aside>
        </div>
      )}
      <AIChatbot1
        user={user}
        onProfileUpdated={handleChatProfileUpdated}
        onNutritionPlanUpdated={handleChatNutritionPlanUpdated}
      />
    </main>
  );
}

// #take note that the code snippet provided is a React component that serves as the main application shell for a fitness app called GymXP. It manages user authentication, displays different views based on the user's status, and provides various components such as a header, workout list, nutrition panel, and AI chatbot integration. The app fetches user profile data from an API and handles sign-in and sign-out functionality.

export default App;
