use rustc_hash::FxHashMap;

use ruff_macros::{ViolationMetadata, derive_message_formats};
use ruff_python_ast::{PythonVersion, Stmt, StmtImport, StmtImportFrom};
use ruff_python_semantic::{BindingId, BindingKind, NodeId, Scope, SemanticModel};
use ruff_text_size::{Ranged, TextRange, TextSize};

use crate::checkers::ast::Checker;
use crate::rules::flake8_tidy_imports::rules::{
    BannedModuleImportPolicies, is_immediate_resolution_reference,
};
use crate::rules::flake8_tidy_imports::settings::ImportSelector;
use crate::{Edit, Fix, FixAvailability, Violation};

/// ## What it does
/// Enforces the configured lazy-import policy in contexts where `lazy import`
/// is legal.
///
/// ## Why is this bad?
/// Python 3.15 adds support for `lazy import` and `lazy from ... import ...`,
/// which defer the actual import work until the imported name is first used.
///
/// Depending on the policy, some modules should be imported lazily to defer
/// import work until the name is first used, while others should remain eager
/// to preserve import-time side effects.
///
/// This rule ignores contexts in which `lazy import` is invalid, such as
/// functions, classes, `try`/`except` blocks, `__future__` imports, and
/// `from ... import *` statements.
///
/// ## Example
/// ```python
/// import typing
/// ```
///
/// Use instead:
/// ```python
/// lazy import typing
/// ```
///
/// ## Options
/// - `lint.flake8-tidy-imports.require-lazy`
/// - `lint.flake8-tidy-imports.ban-lazy`
#[derive(ViolationMetadata)]
#[violation_metadata(preview_since = "0.15.6")]
pub(crate) struct LazyImportMismatch {
    policy: LazyImportPolicy,
    name: Option<String>,
}

#[derive(Debug, Copy, Clone)]
enum LazyImportPolicy {
    RequireLazy,
    BanLazy,
}

impl Violation for LazyImportMismatch {
    const FIX_AVAILABILITY: FixAvailability = FixAvailability::Always;

    #[derive_message_formats]
    fn message(&self) -> String {
        match (self.policy, &self.name) {
            (LazyImportPolicy::RequireLazy, Some(name)) => {
                format!("`{name}` should be imported lazily")
            }
            (LazyImportPolicy::RequireLazy, None) => {
                "Use a `lazy` import instead of an eager import".to_string()
            }
            (LazyImportPolicy::BanLazy, Some(name)) => {
                format!("`{name}` should be imported eagerly")
            }
            (LazyImportPolicy::BanLazy, None) => {
                "Use an eager import instead of a `lazy` import".to_string()
            }
        }
    }

    fn fix_title(&self) -> Option<String> {
        Some(match self.policy {
            LazyImportPolicy::RequireLazy => "Convert to a lazy import".to_string(),
            LazyImportPolicy::BanLazy => "Convert to an eager import".to_string(),
        })
    }
}

/// TID254 (`ban-lazy` policy)
///
/// The `require-lazy` policy is *not* handled here: it's deferred until the whole module has been
/// visited. See [`lazy_import_mismatch_deferred`] for why.
pub(crate) fn lazy_import_mismatch(checker: &Checker, stmt: &Stmt) {
    let Some(LazyImportPolicy::BanLazy) = lazy_import_policy(checker, stmt) else {
        return;
    };

    let selector = &checker.settings().flake8_tidy_imports.ban_lazy;
    report_matching_imports(checker, stmt, LazyImportPolicy::BanLazy, selector);
}

/// TID254 (`require-lazy` policy)
///
/// Unlike `ban-lazy`, `require-lazy` diagnostics are deferred until the whole module has been
/// visited and all references are known, rather than being reported as soon as the import
/// statement itself is visited. `lazy import` is only legal at module scope (see
/// [`Checker::lazy_import_context`]), so this only ever needs to consider the module scope's
/// bindings.
///
/// Reporting `require-lazy` eagerly, without knowing how the imported name is used later in the
/// module, can conflict with `lazy-import-immediately-resolved` (TID255): if a name is both
/// required to be lazy by `require-lazy` and used immediately at module scope, TID254 would ask to
/// add `lazy`, TID255 would immediately ask to remove it again, and the two fixes would oscillate
/// forever instead of converging (see [astral-sh/ruff#25418]). Waiting until every reference is
/// known lets us simply skip the `require-lazy` diagnostic in that case, since making the import
/// lazy isn't achievable there anyway.
///
/// [astral-sh/ruff#25418]: https://github.com/astral-sh/ruff/issues/25418
pub(crate) fn lazy_import_mismatch_deferred(checker: &Checker, scope: &Scope) {
    if checker.target_version() < PythonVersion::PY315 {
        return;
    }

    let semantic = checker.semantic();

    let mut bindings_by_statement: FxHashMap<NodeId, Vec<BindingId>> = FxHashMap::default();
    for binding_id in scope.binding_ids() {
        let binding = semantic.binding(binding_id);
        if matches!(
            binding.kind,
            BindingKind::Import(_) | BindingKind::SubmoduleImport(_) | BindingKind::FromImport(_)
        ) && let Some(node_id) = binding.source
        {
            bindings_by_statement
                .entry(node_id)
                .or_default()
                .push(binding_id);
        }
    }

    let selector = &checker.settings().flake8_tidy_imports.require_lazy;

    #[expect(
        clippy::iter_over_hash_type,
        reason = "diagnostics are sorted by location before being reported to the user"
    )]
    for (node_id, binding_ids) in bindings_by_statement {
        let stmt = semantic.statement(node_id);
        if !is_require_lazy_candidate(semantic, stmt, node_id) {
            continue;
        }

        let is_immediately_resolved = binding_ids.iter().any(|&binding_id| {
            semantic
                .binding(binding_id)
                .references()
                .any(|reference_id| {
                    is_immediate_resolution_reference(
                        semantic,
                        semantic.reference(reference_id),
                        checker.source_type,
                    )
                })
        });
        if is_immediately_resolved {
            continue;
        }

        report_matching_imports(checker, stmt, LazyImportPolicy::RequireLazy, selector);
    }
}

/// Return `true` if `stmt` is an eager (non-lazy) import that `lazy import` syntax could legally
/// apply to.
///
/// This mirrors the eligibility checks in [`lazy_import_policy`] and
/// [`Checker::lazy_import_context`], but works from a stored [`NodeId`] rather than the model's
/// current traversal position, since it runs once the whole module has already been visited.
fn is_require_lazy_candidate(semantic: &SemanticModel, stmt: &Stmt, node_id: NodeId) -> bool {
    let is_lazy = match stmt {
        Stmt::Import(StmtImport { is_lazy, .. }) => *is_lazy,
        Stmt::ImportFrom(StmtImportFrom {
            module,
            names,
            is_lazy,
            ..
        }) => {
            if matches!(module.as_deref(), Some("__future__"))
                || names.iter().any(|alias| alias.name.as_str() == "*")
            {
                return false;
            }
            *is_lazy
        }
        _ => return false,
    };
    if is_lazy {
        return false;
    }

    // `lazy import` is invalid inside `try`/`except` blocks.
    !semantic
        .statements(node_id)
        .skip(1)
        .any(|stmt| matches!(stmt, Stmt::Try(_)))
}

fn lazy_import_policy(checker: &Checker, stmt: &Stmt) -> Option<LazyImportPolicy> {
    if checker.target_version() < PythonVersion::PY315 || checker.lazy_import_context().is_some() {
        return None;
    }

    match stmt {
        Stmt::Import(StmtImport { is_lazy, .. }) => Some(if *is_lazy {
            LazyImportPolicy::BanLazy
        } else {
            LazyImportPolicy::RequireLazy
        }),
        Stmt::ImportFrom(StmtImportFrom {
            module,
            names,
            is_lazy,
            ..
        }) => {
            if matches!(module.as_deref(), Some("__future__"))
                || names.iter().any(|alias| alias.name.as_str() == "*")
            {
                None
            } else {
                Some(if *is_lazy {
                    LazyImportPolicy::BanLazy
                } else {
                    LazyImportPolicy::RequireLazy
                })
            }
        }
        _ => None,
    }
}

fn report_matching_imports(
    checker: &Checker,
    stmt: &Stmt,
    policy: LazyImportPolicy,
    selector: &ImportSelector,
) {
    if !selector.includes_all() {
        for (import_policy, node) in &BannedModuleImportPolicies::new(stmt, checker) {
            if let Some(m) = selector.find(&import_policy) {
                report_lazy_import_policy(checker, stmt, node.range(), m.name(), policy);
            }
        }
        return;
    }

    match stmt {
        Stmt::Import(_) => {
            for (import_policy, node) in &BannedModuleImportPolicies::new(stmt, checker) {
                if let Some(m) = selector.find(&import_policy) {
                    report_lazy_import_policy(checker, stmt, node.range(), m.name(), policy);
                }
            }
        }
        Stmt::ImportFrom(_) => {
            for (import_policy, node) in &BannedModuleImportPolicies::new(stmt, checker) {
                if !node.is_alias() && selector.find(&import_policy).is_some() {
                    report_lazy_import_policy(checker, stmt, node.range(), None, policy);
                    break;
                }
            }
        }
        _ => {}
    }
}

fn report_lazy_import_policy(
    checker: &Checker,
    stmt: &Stmt,
    range: ruff_text_size::TextRange,
    name: Option<String>,
    policy: LazyImportPolicy,
) {
    let mut diagnostic = checker.report_diagnostic(LazyImportMismatch { policy, name }, range);
    match policy {
        LazyImportPolicy::RequireLazy => {
            diagnostic.set_fix(Fix::unsafe_edit(Edit::insertion(
                "lazy ".to_string(),
                stmt.start(),
            )));
        }
        LazyImportPolicy::BanLazy => {
            diagnostic.set_fix(Fix::unsafe_edit(Edit::range_deletion(TextRange::at(
                stmt.start(),
                TextSize::from(5),
            ))));
        }
    }
}
