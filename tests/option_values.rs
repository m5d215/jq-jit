//! Values given on the command line must reach the filter unchanged.

use std::process::Command;

fn run(args: &[&str]) -> (String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_jq-jit")).args(args).output().expect("spawn");
    (String::from_utf8(out.stdout).unwrap(), String::from_utf8(out.stderr).unwrap())
}

/// `-abc` is short for `-a -b -c` only where an option is expected.
#[test]
fn option_like_values_are_not_split() {
    for value in ["-foo", "-abc", "-rn", "-c", "--x", "-"] {
        let expected = (format!("\"{value}\"\n"), String::new());
        assert_eq!(run(&["-nc", "--arg", "v", value, "$v"]), expected);
        assert_eq!(run(&["-nc", "--args", "$ARGS.positional[]", "--", value]), expected);
    }
    assert_eq!(run(&["-nr", "--arg", "v", "-n", "$v"]).0, "-n\n", "combined flags still split");
}

/// Expected values are jq 1.8.2's.
#[test]
fn json_values_that_are_not_literals() {
    for (value, printed, kind) in [
        ("nan", "null", "number"),
        ("-nan", "null", "number"),
        ("Infinity", "1.7976931348623157e+308", "number"),
        ("-Infinity", "-1.7976931348623157e+308", "number"),
        ("-0", "-0", "number"),
        ("01.50", "1.50", "number"),
        ("[-0,{\"a\":nan},[],{}]", "[-0,{\"a\":null},[],{}]", "array"),
    ] {
        let expected = format!("{printed}\n\"{kind}\"\n");
        assert_eq!(run(&["-nc", "--argjson", "v", value, "$v, ($v | type)"]), (expected, String::new()), "{value}");
        let named = run(&["-nc", "--argjson", "v", value, "$ARGS.named.v"]);
        assert_eq!(named, (format!("{printed}\n"), String::new()), "{value}");
    }
}
