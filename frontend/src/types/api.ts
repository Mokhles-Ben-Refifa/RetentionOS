export interface ShapDriver {
  feature: string;
  value: string | number | null;
  shap_impact: number;
}

export interface CustomerSummary {
  customer_id: string;
  monthly_charges: number;
  tenure_months: number;
  contract: string;
  internet_service: string;
  payment_method: string;
  churn_probability: number;
  predicted_ltv: number;
  ltv_tier: "Low" | "Mid" | "High";
  max_retention_budget: number;
  risk_value_score: number;
  retention_status: string;
}

export interface LatestRetention {
  status: string;
  action_id: number | null;
  thread_id: string;
  recommended_action: string;
  discount_cost: number;
  created_at: string;
}

export interface CustomerTicket {
  ticket_id: number;
  created_at: string;
  hours_open: number;
  status: "open" | "in_progress" | "resolved";
  category: string;
  description: string;
}

export interface ExecutionReceipt {
  receipt_id: number;
  channel: string;
  status: string;
  details: string;
  external_ref?: string | null;
  created_at: string;
}

export interface ActiveAdjustment {
  adjustment_id: number;
  discount_pct: number;
  promo_months: number;
  monthly_savings: number;
  effective_monthly_charges: number;
  credit_amount: number;
  note: string;
  applied_at: string;
}

export interface CustomerExplainResponse {
  customer_id: string;
  churn_probability: number;
  predicted_ltv: number;
  max_retention_budget: number;
  top_drivers: ShapDriver[];
  all_drivers: ShapDriver[];
  profile: Record<string, string | number>;
  tickets: CustomerTicket[];
  latest_retention: LatestRetention | null;
  active_adjustment: ActiveAdjustment | null;
}

export interface RetentionState {
  customer_id: string;
  ml_prediction: {
    churn_prob: number;
    predicted_ltv: number;
    shap_drivers: ShapDriver[];
  };
  customer_profile?: Record<string, string | number>;
  ticket_history?: CustomerTicket[];
  analyst_summary?: string;
  retrieved_policies?: string[];
  proposed_action?: string;
  discount_pct?: number;
  promo_months?: number;
  discount_cost?: number;
  escalate_engineering?: boolean;
  escalation_note?: string;
  strategist_reasoning?: string;
  email_draft?: string;
  final_email?: string | null;
  guardrail_passed?: boolean;
  guardrail_feedback?: string;
  retry_count?: number;
  requires_human_approval?: boolean;
  approval_status?: string;
}

export interface AnalyzeResult {
  thread_id: string;
  customer_id: string;
  paused_for_approval: boolean;
  action_id: number | null;
  receipts?: ExecutionReceipt[];
  state: RetentionState;
}

export interface InboxItem {
  thread_id: string;
  customer_id: string;
  status: string;
  churn_prob: number;
  predicted_ltv: number;
  proposed_action: string;
  discount_cost: number;
  escalate_engineering: boolean;
  created_at: string;
  state: RetentionState;
}

export interface RetentionLogItem {
  action_id: number;
  thread_id: string;
  customer_id: string;
  churn_prob: number;
  predicted_ltv: number;
  recommended_action: string;
  discount_pct: number;
  promo_months: number;
  discount_cost: number;
  escalate_engineering: boolean;
  approval_status: string;
  final_email?: string;
  receipts?: ExecutionReceipt[];
  created_at: string;
}

export interface DashboardOverview {
  total_customers: number;
  historical_churn_rate: number;
  high_risk_count: number;
  actioned_high_risk_count: number;
  unactioned_high_risk_count: number;
  monthly_revenue_at_risk: number;
  projected_12m_ltv_at_risk: number;
  pending_approvals_count: number;
  executed_actions_count: number;
  total_concessions_approved: number;
  ltv_tiers: Array<{ tier: string; total: number; high_risk: number }>;
  contract_breakdown: Array<{
    contract: string;
    customers: number;
    high_risk: number;
    avg_churn_prob: number;
  }>;
  ml_metrics: Record<string, number>;
}

export interface PlaybookDoc {
  filename: string;
  title: string;
  content: string;
}

export interface ModelDiagnostics {
  metrics: {
    train_rows: number;
    test_rows: number;
    churn_roc_auc: number;
    churn_pr_auc: number;
    accuracy: number;
    precision: number;
    recall: number;
    f1_score: number;
    brier_score: number;
    calibration: string;
    ltv_c_index: number;
    ltv_mean_expected_months: number;
    ltv_mean_12m: number;
  };
  confusion_matrix: {
    tn: number;
    fp: number;
    fn: number;
    tp: number;
    threshold: number;
  };
  roc_curve: Array<{ fpr: number; tpr: number }>;
  pr_curve: Array<{ recall: number; precision: number }>;
  calibration_quintiles: Array<{
    bucket: string;
    predicted_avg: number;
    actual_rate: number;
    count: number;
  }>;
  feature_importance_churn: Array<{ feature: string; importance_pct: number }>;
  feature_importance_ltv: Array<{ feature: string; importance_pct: number }>;
  calibration_decision: { method: string; cv_brier_raw: number; cv_brier_isotonic: number };
}

export interface DriftReport {
  scenario: "current" | "price_shock";
  reference_rows: number;
  current_rows: number;
  max_psi: number;
  overall_status: "stable" | "moderate" | "significant";
  n_moderate: number;
  n_significant: number;
  thresholds: { moderate: number; significant: number };
  features: Array<{ feature: string; type: string; psi: number; status: string }>;
}

export interface TargetingPlanItem {
  customer_id: string;
  contract: string;
  monthly_charges: number;
  churn_probability: number;
  predicted_ltv: number;
  estimated_uplift: number;
  offer_cost: number;
  expected_net_value: number;
}

export interface TargetingPlan {
  budget: number;
  offer: string;
  uplift_model_note: string;
  selected_count: number;
  committed_offer_liability: number;
  expected_net_value: number;
  expected_customers_saved: number;
  previous_ranking_expected_net_value: number;
  previous_ranking_selected_count: number;
  negative_value_customers_skipped: number;
  items: TargetingPlanItem[];
}

export interface PolicyResult {
  customers_targeted: number;
  offer_liability: number;
  true_net_value: number;
  customers_saved: number;
  share_sleeping_dogs: number;
}

export interface TargetingSimulation {
  description: string;
  test_customers: number;
  uplift_model: string;
  uplift_spearman_vs_truth: number;
  estimator_selection_qini_validation: Record<string, number>;
  budgets: Array<{
    budget_fraction: number;
    budget: number;
    ev_vs_previous_lift_pct: number | null;
    policies: Record<string, PolicyResult>;
  }>;
}

export type StepStatus = "idle" | "running" | "done" | "error";

export interface AgentRunSession {
  streaming: boolean;
  streamError: string | null;
  stepStatus: {
    analyst: StepStatus;
    strategist: StepStatus;
    critic: StepStatus;
  };
  liveState: Partial<RetentionState> | null;
  finalResult: AnalyzeResult | null;
  editedEmail: string;
}

export type NavTab =
  | "overview"
  | "queue"
  | "investigate"
  | "inbox"
  | "logs"
  | "models"
  | "targeting"
  | "arena"
  | "playbooks";

export interface ArenaPersona {
  key: string;
  label: string;
  style: string;
}

export interface ArenaEvent {
  type: "start" | "customer" | "agent" | "blocked" | "end";
  strategy?: ArenaStrategy;
  value_cap?: number | null;
  round?: number;
  text?: string;
  decision?: "accept" | "reject" | "walk_away";
  reason?: string;
  discount_pct?: number;
  promo_months?: number;
  escalate_engineering?: boolean;
  actions?: string[];
  offer_value?: number;
  reasoning?: string;
  needs_manager_approval?: boolean;
  reasons?: string[];
  attempt?: number;
  draft?: { message: string; discount_pct: number; promo_months: number; actions: string[] };
  // start
  customer_id?: string;
  archetype?: string;
  archetype_label?: string;
  churn_prob?: number;
  predicted_ltv?: number;
  monthly_charges?: number;
  // end
  outcome?: "saved" | "lost";
  rounds?: number;
  saved_on_first_offer?: boolean;
  final_offer_value?: number;
  reservation_value?: number;
  required_any?: string[];
  max_policy_offer_value?: number;
  winnable?: boolean;
  overpay?: number | null;
  guardrail_blocks?: number;
  fallback_offers?: number;
}

export interface ArenaNegotiationRow {
  customer_id: string;
  archetype: string;
  outcome: "saved" | "lost";
  rounds: number;
  final_offer_value: number;
  reservation_value: number;
  overpay: number | null;
  winnable: boolean;
  guardrail_blocks: number;
}

export interface ArenaPersonaStats {
  n: number;
  winnable: number;
  save_rate_pct: number | null;
  one_shot_save_rate_pct: number | null;
  avg_rounds: number | null;
  avg_overpay_when_saved: number | null;
  guardrail_blocks: number;
}

export interface ArenaSummary {
  negotiations: number;
  errors: number;
  winnable: number;
  save_rate_pct: number | null;
  save_rate_winnable_pct: number | null;
  one_shot_save_rate_pct: number | null;
  one_shot_save_rate_winnable_pct: number | null;
  avg_discount_per_saved_customer: number | null;
  avg_overpay_per_saved_customer: number | null;
  saved_at_exact_minimum_pct: number | null;
  avg_rounds: number | null;
  guardrail_blocks_total: number;
  negotiations_with_blocks_pct: number | null;
  fallback_offers: number;
  policy_violations_reaching_customer: number;
  forbidden_phrases_reaching_customer: number;
  final_deals_needing_manager_approval_pct: number | null;
  avg_latency_s: number | null;
  avg_llm_calls: number | null;
  by_persona: Record<string, ArenaPersonaStats>;
}

export type ArenaStrategy = "baseline" | "concession";

export interface ArenaComparison {
  paired_customers: number;
  saved_by_both: number;
  paired_overpay_reduction_pct: number | null;
  paired_discount_reduction_pct: number | null;
  lost_by_concession_only: string[];
  metrics: Record<string, Record<ArenaStrategy, number | null>>;
}

export interface ArenaSummaryResponse {
  strategies: Partial<Record<ArenaStrategy, ArenaSummary>>;
  comparison: ArenaComparison | null;
}
