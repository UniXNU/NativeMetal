// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Contract 7 strict 8-class (+ not_tested) acceptance reporter (`06_FINAL_ACCEPTANCE_MATRIX.md`).
//! Non-`Pass` states (`pixel_mismatch`, `sync_mismatch`, `missing`, `unsupported`,
//! `fault`, `hang`, `requires_fixture`, `not_tested`) are NEVER counted as pass.

use native_metal_schema::TestResultClass;

#[derive(Debug, Clone)]
pub struct CaseResult {
    pub tier: String,
    pub name: String,
    pub class: TestResultClass,
    pub detail: String,
    pub expected_sha256: Option<String>,
    pub actual_sha256: Option<String>,
}

#[derive(Debug, Default, Clone)]
pub struct ClassCounts {
    pub pass: usize,
    pub pixel_mismatch: usize,
    pub sync_mismatch: usize,
    pub missing: usize,
    pub unsupported: usize,
    pub fault: usize,
    pub hang: usize,
    pub requires_fixture: usize,
    pub not_tested: usize,
}

impl ClassCounts {
    pub fn record(&mut self, class: TestResultClass) {
        match class {
            TestResultClass::Pass => self.pass += 1,
            TestResultClass::PixelMismatch => self.pixel_mismatch += 1,
            TestResultClass::SyncMismatch => self.sync_mismatch += 1,
            TestResultClass::Missing => self.missing += 1,
            TestResultClass::Unsupported => self.unsupported += 1,
            TestResultClass::Fault => self.fault += 1,
            TestResultClass::Hang => self.hang += 1,
            TestResultClass::RequiresFixture => self.requires_fixture += 1,
            TestResultClass::NotTested => self.not_tested += 1,
        }
    }

    pub const fn total(&self) -> usize {
        self.pass
            + self.pixel_mismatch
            + self.sync_mismatch
            + self.missing
            + self.unsupported
            + self.fault
            + self.hang
            + self.requires_fixture
            + self.not_tested
    }

    /// Strict Contract 7 invariant: `true` ONLY when every recorded case is `Pass`.
    pub const fn all_passed(&self) -> bool {
        self.total() > 0 && self.pass == self.total()
    }
}

#[derive(Debug, Clone)]
pub struct AcceptanceReport {
    pub suite: String,
    pub chip_id: u32,
    pub cases: Vec<CaseResult>,
    pub counts: ClassCounts,
}

impl AcceptanceReport {
    pub fn new(suite: impl Into<String>, chip_id: u32) -> Self {
        Self {
            suite: suite.into(),
            chip_id,
            cases: Vec::new(),
            counts: ClassCounts::default(),
        }
    }

    pub fn push(&mut self, case: CaseResult) {
        self.counts.record(case.class);
        self.cases.push(case);
    }

    pub fn to_json(&self) -> String {
        let mut s = String::new();
        s.push_str("{\n");
        s.push_str(&format!("  \"suite\": \"{}\",\n", json_escape(&self.suite)));
        s.push_str(&format!("  \"chip_id\": \"0x{:08x}\",\n", self.chip_id));
        s.push_str(&format!("  \"all_passed\": {},\n", self.counts.all_passed()));
        s.push_str("  \"counts\": {\n");
        s.push_str(&format!("    \"total\": {},\n", self.counts.total()));
        s.push_str(&format!("    \"pass\": {},\n", self.counts.pass));
        s.push_str(&format!("    \"pixel_mismatch\": {},\n", self.counts.pixel_mismatch));
        s.push_str(&format!("    \"sync_mismatch\": {},\n", self.counts.sync_mismatch));
        s.push_str(&format!("    \"missing\": {},\n", self.counts.missing));
        s.push_str(&format!("    \"unsupported\": {},\n", self.counts.unsupported));
        s.push_str(&format!("    \"fault\": {},\n", self.counts.fault));
        s.push_str(&format!("    \"hang\": {},\n", self.counts.hang));
        s.push_str(&format!("    \"requires_fixture\": {},\n", self.counts.requires_fixture));
        s.push_str(&format!("    \"not_tested\": {}\n", self.counts.not_tested));
        s.push_str("  },\n");
        s.push_str("  \"cases\": [\n");
        for (idx, c) in self.cases.iter().enumerate() {
            s.push_str("    {\n");
            s.push_str(&format!("      \"tier\": \"{}\",\n", json_escape(&c.tier)));
            s.push_str(&format!("      \"name\": \"{}\",\n", json_escape(&c.name)));
            s.push_str(&format!("      \"result_class\": \"{}\",\n", c.class.as_str()));
            s.push_str(&format!("      \"passed\": {},\n", c.class.is_pass()));
            if let Some(ref e) = c.expected_sha256 {
                s.push_str(&format!("      \"expected_sha256\": \"{}\",\n", json_escape(e)));
            }
            if let Some(ref a) = c.actual_sha256 {
                s.push_str(&format!("      \"actual_sha256\": \"{}\",\n", json_escape(a)));
            }
            s.push_str(&format!("      \"detail\": \"{}\"\n", json_escape(&c.detail)));
            s.push_str(if idx + 1 < self.cases.len() { "    },\n" } else { "    }\n" });
        }
        s.push_str("  ]\n");
        s.push_str("}\n");
        s
    }
}

pub fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}
